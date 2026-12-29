//! Eigenvalue solvers for tridiagonal matrices
//!
//! This module provides specialized solvers for tridiagonal matrices,
//! which are much faster than general eigenvalue solvers.

use scirs2_core::ndarray::{Array1, Array2, ArrayView1, ScalarOperand};
use scirs2_core::numeric::{Float, NumAssign};
use std::iter::Sum;

use crate::error::{LinalgError, LinalgResult};

/// Compute eigenvalues of a symmetric tridiagonal matrix.
///
/// This uses the QR algorithm specialized for tridiagonal matrices,
/// which is much faster than the general case.
///
/// # Arguments
///
/// * `diagonal` - Main diagonal elements
/// * `off_diagonal` - Off-diagonal elements (length should be diagonal.len() - 1)
///
/// # Returns
///
/// * Array of eigenvalues
#[allow(dead_code)]
pub fn tridiagonal_eigvalsh<F>(
    diagonal: &ArrayView1<F>,
    off_diagonal: &ArrayView1<F>,
) -> LinalgResult<Array1<F>>
where
    F: Float + NumAssign + Sum + Send + Sync + scirs2_core::ndarray::ScalarOperand + 'static,
{
    super::tridiagonal_eigvalsh(diagonal, off_diagonal)
}

/// Compute eigenvalues and eigenvectors of a symmetric tridiagonal matrix.
///
/// This uses the QR algorithm specialized for tridiagonal matrices,
/// which is much faster than the general case.
///
/// # Arguments
///
/// * `diagonal` - Main diagonal elements
/// * `off_diagonal` - Off-diagonal elements (length should be diagonal.len() - 1)
///
/// # Returns
///
/// * Tuple containing eigenvalues and eigenvectors
#[allow(dead_code)]
pub fn tridiagonal_eigh<F>(
    diagonal: &ArrayView1<F>,
    off_diagonal: &ArrayView1<F>,
) -> LinalgResult<(Array1<F>, Array2<F>)>
where
    F: Float + NumAssign + Sum + Send + Sync + scirs2_core::ndarray::ScalarOperand + 'static,
{
    super::tridiagonal_eigh(diagonal, off_diagonal)
}
