//! Matrix hyperbolic functions

use scirs2_core::ndarray::{Array2, ArrayView2};
use scirs2_core::numeric::{Float, NumAssign, One};
use std::iter::Sum;

use super::kernel::evaluate;
use crate::error::LinalgResult;
use scirs2_core::numeric::matrix_functions as kernel;

/// Compute the matrix hyperbolic cosine.
///
/// The matrix hyperbolic cosine is computed using:
/// cosh(A) = (exp(A) + exp(-A)) / 2
///
/// Matrices with a 1-norm up to 1 use the series I + A²/2! + A⁴/4! + A⁶/6! + ...
///
/// # Arguments
///
/// * `a` - Input square matrix
///
/// # Returns
///
/// * Matrix hyperbolic cosine of a
///
/// # Examples
///
/// ```
/// use scirs2_core::ndarray::array;
/// use scirs2_linalg::matrix_functions::coshm;
///
/// let a = array![[0.0_f64, 1.0], [1.0, 0.0]];
/// let cosh_a = coshm(&a.view()).expect("Operation failed");
/// ```
#[allow(dead_code)]
pub fn coshm<F>(a: &ArrayView2<F>) -> LinalgResult<Array2<F>>
where
    F: Float + NumAssign + Sum + One + Send + Sync + scirs2_core::ndarray::ScalarOperand + 'static,
{
    evaluate(a, kernel::coshm)
}

/// Compute the matrix hyperbolic sine.
///
/// The matrix hyperbolic sine is computed using:
/// sinh(A) = (exp(A) - exp(-A)) / 2
///
/// Matrices with a 1-norm up to 1 use the series A + A³/3! + A⁵/5! + A⁷/7! + ...
///
/// # Arguments
///
/// * `a` - Input square matrix
///
/// # Returns
///
/// * Matrix hyperbolic sine of a
///
/// # Examples
///
/// ```
/// use scirs2_core::ndarray::array;
/// use scirs2_linalg::matrix_functions::sinhm;
///
/// let a = array![[0.0_f64, 1.0], [1.0, 0.0]];
/// let sinh_a = sinhm(&a.view()).expect("Operation failed");
/// ```
#[allow(dead_code)]
pub fn sinhm<F>(a: &ArrayView2<F>) -> LinalgResult<Array2<F>>
where
    F: Float + NumAssign + Sum + One + Send + Sync + scirs2_core::ndarray::ScalarOperand + 'static,
{
    evaluate(a, kernel::sinhm)
}

/// Compute the matrix hyperbolic tangent.
///
/// The matrix hyperbolic tangent is computed as tanh(A) = sinh(A) * cosh(A)^{-1}
///
/// # Arguments
///
/// * `a` - Input square matrix
///
/// # Returns
///
/// * Matrix hyperbolic tangent of a
///
/// # Examples
///
/// ```
/// use scirs2_core::ndarray::array;
/// use scirs2_linalg::matrix_functions::tanhm;
///
/// let a = array![[0.1_f64, 0.0], [0.0, 0.1]];
/// let tanh_a = tanhm(&a.view()).expect("Operation failed");
/// ```
#[allow(dead_code)]
pub fn tanhm<F>(a: &ArrayView2<F>) -> LinalgResult<Array2<F>>
where
    F: Float + NumAssign + Sum + One + Send + Sync + scirs2_core::ndarray::ScalarOperand + 'static,
{
    evaluate(a, kernel::tanhm)
}
