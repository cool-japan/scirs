//! Matrix trigonometric functions

use scirs2_core::ndarray::{Array2, ArrayView2};
use scirs2_core::numeric::{Float, NumAssign, One};
use std::iter::Sum;

use super::kernel::evaluate;
use crate::error::LinalgResult;
use scirs2_core::numeric::matrix_functions as kernel;

/// Compute the matrix cosine.
///
/// The matrix cosine is computed using the matrix exponential:
/// cos(A) = (exp(iA) + exp(-iA)) / 2
///
/// For real matrices this is the real part of exp(iA). Matrices with a 1-norm up to 1 use the
/// series I - A²/2! + A⁴/4! - A⁶/6! + ...
///
/// # Arguments
///
/// * `a` - Input square matrix
///
/// # Returns
///
/// * Matrix cosine of a
///
/// # Examples
///
/// ```
/// use scirs2_core::ndarray::array;
/// use scirs2_linalg::matrix_functions::cosm;
///
/// let a = array![[0.0_f64, 1.0], [-1.0, 0.0]]; // Rotation matrix
/// let cos_a = cosm(&a.view()).expect("Operation failed");
/// ```
#[allow(dead_code)]
pub fn cosm<F>(a: &ArrayView2<F>) -> LinalgResult<Array2<F>>
where
    F: Float + NumAssign + Sum + One + Send + Sync + scirs2_core::ndarray::ScalarOperand + 'static,
{
    evaluate(a, kernel::cosm)
}

/// Compute the matrix sine.
///
/// The matrix sine is computed using the matrix exponential:
/// sin(A) = (exp(iA) - exp(-iA)) / (2i)
///
/// For real matrices this is the imaginary part of exp(iA). Matrices with a 1-norm up to 1 use
/// the series A - A³/3! + A⁵/5! - A⁷/7! + ...
///
/// # Arguments
///
/// * `a` - Input square matrix
///
/// # Returns
///
/// * Matrix sine of a
///
/// # Examples
///
/// ```
/// use scirs2_core::ndarray::array;
/// use scirs2_linalg::matrix_functions::sinm;
///
/// let a = array![[0.0_f64, 1.0], [-1.0, 0.0]]; // Rotation matrix
/// let sin_a = sinm(&a.view()).expect("Operation failed");
/// ```
#[allow(dead_code)]
pub fn sinm<F>(a: &ArrayView2<F>) -> LinalgResult<Array2<F>>
where
    F: Float + NumAssign + Sum + One + Send + Sync + scirs2_core::ndarray::ScalarOperand + 'static,
{
    evaluate(a, kernel::sinm)
}

/// Compute the matrix tangent.
///
/// The matrix tangent is computed as tan(A) = sin(A) * cos(A)^{-1}
///
/// # Arguments
///
/// * `a` - Input square matrix
///
/// # Returns
///
/// * Matrix tangent of a
///
/// # Examples
///
/// ```
/// use scirs2_core::ndarray::array;
/// use scirs2_linalg::matrix_functions::tanm;
///
/// let a = array![[0.1_f64, 0.0], [0.0, 0.1]];
/// let tan_a = tanm(&a.view()).expect("Operation failed");
/// ```
#[allow(dead_code)]
pub fn tanm<F>(a: &ArrayView2<F>) -> LinalgResult<Array2<F>>
where
    F: Float + NumAssign + Sum + One + Send + Sync + scirs2_core::ndarray::ScalarOperand + 'static,
{
    evaluate(a, kernel::tanm)
}

/// Compute the matrix arccosine.
///
/// This function computes arccos(A) for a matrix A.
/// The implementation uses the identity: arccos(A) = -i * log(A + i * sqrt(I - A²))
///
/// # Errors
///
/// If a real eigenvalue lies outside of `[-1, 1]`, where the result is not real, and for
/// matrices that are not square or not finite.
///
/// # Arguments
///
/// * `a` - Input square matrix
///
/// # Returns
///
/// * Matrix arccosine of a
///
/// # Examples
///
/// ```
/// use scirs2_core::ndarray::array;
/// use scirs2_linalg::matrix_functions::acosm;
///
/// let a = array![[0.5_f64, 0.0], [0.0, 0.5]];
/// let acos_a = acosm(&a.view()).expect("Operation failed");
/// ```
#[allow(dead_code)]
pub fn acosm<F>(a: &ArrayView2<F>) -> LinalgResult<Array2<F>>
where
    F: Float + NumAssign + Sum + One + Send + Sync + scirs2_core::ndarray::ScalarOperand + 'static,
{
    evaluate(a, kernel::acosm)
}

/// Compute the matrix arcsine.
///
/// This function computes arcsin(A) for a matrix A.
/// The implementation uses the identity: arcsin(A) = -i * log(i * A + sqrt(I - A²))
///
/// # Errors
///
/// If a real eigenvalue lies outside of `[-1, 1]`, where the result is not real, and for
/// matrices that are not square or not finite.
///
/// # Arguments
///
/// * `a` - Input square matrix
///
/// # Returns
///
/// * Matrix arcsine of a
///
/// # Examples
///
/// ```
/// use scirs2_core::ndarray::array;
/// use scirs2_linalg::matrix_functions::asinm;
///
/// let a = array![[0.5_f64, 0.0], [0.0, 0.5]];
/// let asin_a = asinm(&a.view()).expect("Operation failed");
/// ```
#[allow(dead_code)]
pub fn asinm<F>(a: &ArrayView2<F>) -> LinalgResult<Array2<F>>
where
    F: Float + NumAssign + Sum + One + Send + Sync + scirs2_core::ndarray::ScalarOperand + 'static,
{
    evaluate(a, kernel::asinm)
}

/// Compute the matrix arctangent.
///
/// This function computes arctan(A) for a matrix A.
/// The implementation uses the identity: arctan(A) = (i/2) * log((I + iA) / (I - iA))
///
/// # Arguments
///
/// * `a` - Input square matrix
///
/// # Returns
///
/// * Matrix arctangent of a
///
/// # Examples
///
/// ```
/// use scirs2_core::ndarray::array;
/// use scirs2_linalg::matrix_functions::atanm;
///
/// let a = array![[0.5_f64, 0.0], [0.0, 0.5]];
/// let atan_a = atanm(&a.view()).expect("Operation failed");
/// ```
#[allow(dead_code)]
pub fn atanm<F>(a: &ArrayView2<F>) -> LinalgResult<Array2<F>>
where
    F: Float + NumAssign + Sum + One + Send + Sync + scirs2_core::ndarray::ScalarOperand + 'static,
{
    evaluate(a, kernel::atanm)
}
