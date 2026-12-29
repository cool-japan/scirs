//! Eigenvalue solvers for symmetric matrices
//!
//! This module provides specialized solvers for symmetric matrices,
//! which are more efficient than general eigenvalue solvers.

use scirs2_core::ndarray::{Array1, Array2, ArrayView2, ScalarOperand};
use scirs2_core::numeric::{Float, NumAssign};
use std::iter::Sum;

use crate::error::{LinalgError, LinalgResult};

/// Compute eigenvalues and eigenvectors of a symmetric matrix.
///
/// The eigenvalues ascend; the eigenvectors are the columns.
///
/// # Arguments
///
/// * `a` - Input symmetric matrix
///
/// # Returns
///
/// * Tuple containing eigenvalues and eigenvectors
#[allow(dead_code)]
pub fn symmetric_eigh<F>(a: &ArrayView2<F>) -> LinalgResult<(Array1<F>, Array2<F>)>
where
    F: Float + NumAssign + Sum + Send + Sync + scirs2_core::ndarray::ScalarOperand + 'static,
{
    super::partial_eigen(a, a.nrows(), "smallest", None, None)
}

/// Compute just the eigenvalues of a symmetric matrix.
///
/// This is similar to `symmetric_eigh` but only returns the eigenvalues.
///
/// # Arguments
///
/// * `a` - Input symmetric matrix
///
/// # Returns
///
/// * Vector of eigenvalues
#[allow(dead_code)]
pub fn symmetric_eigvalsh<F>(a: &ArrayView2<F>) -> LinalgResult<Array1<F>>
where
    F: Float + NumAssign + Sum + Send + Sync + scirs2_core::ndarray::ScalarOperand + 'static,
{
    Ok(symmetric_eigh(a)?.0)
}
