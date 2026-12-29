//! Eigenvalue solvers for banded matrices
//!
//! This module provides specialized solvers for banded matrices,
//! which are more efficient than general eigenvalue solvers.

use scirs2_core::ndarray::{Array1, Array2, ArrayView2};
use scirs2_core::numeric::{Float, NumAssign, One, Zero};
use std::iter::Sum;

use crate::error::{LinalgError, LinalgResult};
use crate::specialized::BandedMatrix;

/// Compute eigenvalues and eigenvectors of a symmetric banded matrix.
///
/// Elements outside of the band are not read. The eigenvalues ascend; the eigenvectors are the
/// columns.
///
/// # Arguments
///
/// * `a` - Input symmetric banded matrix
///
/// # Returns
///
/// * Tuple containing eigenvalues and eigenvectors
#[allow(dead_code)]
pub fn banded_eigh<F>(a: &ArrayView2<F>, bandwidth: usize) -> LinalgResult<(Array1<F>, Array2<F>)>
where
    F: Float
        + NumAssign
        + Sum
        + One
        + Zero
        + 'static
        + scirs2_core::ndarray::ScalarOperand
        + Send
        + Sync
        + std::fmt::Debug,
{
    super::banded_eigh(a, bandwidth)
}

/// Compute just the eigenvalues of a symmetric banded matrix.
///
/// This is similar to `banded_eigh` but only returns the eigenvalues.
///
/// # Arguments
///
/// * `a` - Input symmetric banded matrix
/// * `bandwidth` - Bandwidth of the matrix
///
/// # Returns
///
/// * Vector of eigenvalues
#[allow(dead_code)]
pub fn banded_eigvalsh<F>(a: &ArrayView2<F>, bandwidth: usize) -> LinalgResult<Array1<F>>
where
    F: Float
        + NumAssign
        + Sum
        + One
        + Zero
        + 'static
        + scirs2_core::ndarray::ScalarOperand
        + Send
        + Sync
        + std::fmt::Debug,
{
    super::banded_eigvalsh(a, bandwidth)
}
