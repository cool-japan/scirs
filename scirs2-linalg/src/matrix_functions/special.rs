//! Special matrix functions including sigmoid, softmax, and sign functions

use scirs2_core::ndarray::{Array2, ArrayView2};
use scirs2_core::numeric::{Float, NumAssign, One};
use std::iter::Sum;

use super::kernel::evaluate;
use crate::error::{LinalgError, LinalgResult};
use crate::validation::validate_decomposition;
use scirs2_core::numeric::matrix_functions as kernel;

/// Compute the softmax function along a specified axis of a matrix.
///
/// The softmax function is defined as:
/// softmax(x_i) = exp(x_i) / Σ_j exp(x_j)
///
/// # Arguments
///
/// * `a` - Input matrix
/// * `axis` - Axis along which to compute softmax (None for element-wise)
///
/// # Returns
///
/// * Matrix with softmax applied
///
/// # Examples
///
/// ```
/// use scirs2_core::ndarray::array;
/// use scirs2_linalg::matrix_functions::softmax;
///
/// let a = array![[1.0_f64, 2.0], [3.0, 4.0]];
/// let soft_a = softmax(&a.view(), Some(1)).expect("Operation failed");
/// ```
#[allow(dead_code)]
pub fn softmax<F>(a: &ArrayView2<F>, axis: Option<usize>) -> LinalgResult<Array2<F>>
where
    F: Float + NumAssign + Sum + One + Send + Sync + scirs2_core::ndarray::ScalarOperand + 'static,
{
    let (nrows, ncols) = a.dim();

    if nrows == 0 || ncols == 0 {
        return Err(LinalgError::ShapeError(
            "Matrix must be non-empty for softmax computation".to_string(),
        ));
    }

    let mut result = Array2::<F>::zeros((nrows, ncols));

    match axis {
        None => {
            // Element-wise softmax (treat as flattened)
            let mut max_val = a[[0, 0]];
            for i in 0..nrows {
                for j in 0..ncols {
                    if a[[i, j]] > max_val {
                        max_val = a[[i, j]];
                    }
                }
            }

            // Compute exp(x - max) for numerical stability
            let mut sum = F::zero();
            for i in 0..nrows {
                for j in 0..ncols {
                    let exp_val = (a[[i, j]] - max_val).exp();
                    result[[i, j]] = exp_val;
                    sum += exp_val;
                }
            }

            // Normalize by sum
            for i in 0..nrows {
                for j in 0..ncols {
                    result[[i, j]] /= sum;
                }
            }
        }
        Some(0) => {
            // Softmax along rows (each column is normalized)
            for j in 0..ncols {
                // Find max in column j
                let mut max_val = a[[0, j]];
                for i in 1..nrows {
                    if a[[i, j]] > max_val {
                        max_val = a[[i, j]];
                    }
                }

                // Compute exp(x - max) and sum
                let mut sum = F::zero();
                for i in 0..nrows {
                    let exp_val = (a[[i, j]] - max_val).exp();
                    result[[i, j]] = exp_val;
                    sum += exp_val;
                }

                // Normalize
                for i in 0..nrows {
                    result[[i, j]] /= sum;
                }
            }
        }
        Some(1) => {
            // Softmax along columns (each row is normalized)
            for i in 0..nrows {
                // Find max in row i
                let mut max_val = a[[i, 0]];
                for j in 1..ncols {
                    if a[[i, j]] > max_val {
                        max_val = a[[i, j]];
                    }
                }

                // Compute exp(x - max) and sum
                let mut sum = F::zero();
                for j in 0..ncols {
                    let exp_val = (a[[i, j]] - max_val).exp();
                    result[[i, j]] = exp_val;
                    sum += exp_val;
                }

                // Normalize
                for j in 0..ncols {
                    result[[i, j]] /= sum;
                }
            }
        }
        Some(axis_val) => {
            return Err(LinalgError::InvalidInputError(format!(
                "Invalid axis {} for 2D matrix. Must be 0, 1, or None",
                axis_val
            )));
        }
    }

    Ok(result)
}

/// Compute the sigmoid function element-wise on a matrix.
///
/// The sigmoid function is defined as:
/// sigmoid(x) = 1 / (1 + exp(-x))
///
/// # Arguments
///
/// * `a` - Input matrix
///
/// # Returns
///
/// * Matrix with sigmoid applied element-wise
///
/// # Examples
///
/// ```
/// use scirs2_core::ndarray::array;
/// use scirs2_linalg::matrix_functions::sigmoid;
///
/// let a = array![[1.0_f64, 2.0], [3.0, 4.0]];
/// let sig_a = sigmoid(&a.view()).expect("Operation failed");
/// ```
#[allow(dead_code)]
pub fn sigmoid<F>(a: &ArrayView2<F>) -> LinalgResult<Array2<F>>
where
    F: Float + NumAssign + Sum + One + Send + Sync + scirs2_core::ndarray::ScalarOperand + 'static,
{
    let (nrows, ncols) = a.dim();
    let mut result = Array2::<F>::zeros((nrows, ncols));

    for i in 0..nrows {
        for j in 0..ncols {
            let x = a[[i, j]];
            // Use numerically stable version: 1 / (1 + exp(-x))
            // For very negative x, this becomes approximately exp(x)
            // For very positive x, this stays close to 1
            if x > F::zero() {
                let exp_neg_x = (-x).exp();
                result[[i, j]] = F::one() / (F::one() + exp_neg_x);
            } else {
                let exp_x = x.exp();
                result[[i, j]] = exp_x / (F::one() + exp_x);
            }
        }
    }

    Ok(result)
}

/// Compute the matrix sign function.
///
/// The matrix sign function is defined as:
/// sign(A) = A * (A²)^{-1/2}
///
/// For eigendecomposition A = VDV^{-1}, this becomes:
/// sign(A) = V * sign(D) * V^{-1}
///
/// where sign(D) is the diagonal matrix with sign(Re λ_i) on the diagonal. It is computed on the
/// complex Schur form, see [`scirs2_core::numeric::matrix_functions`].
///
/// # Errors
///
/// If an eigenvalue lies on the imaginary axis (a diagonal matrix may have zeros: sign(0) = 0),
/// or if the matrix is not square or not finite.
///
/// # Arguments
///
/// * `a` - Input square matrix
///
/// # Returns
///
/// * Matrix sign of a
///
/// # Examples
///
/// ```
/// use scirs2_core::ndarray::array;
/// use scirs2_linalg::matrix_functions::signm;
///
/// let a = array![[2.0_f64, 0.0], [0.0, -3.0]];
/// let sign_a = signm(&a.view()).expect("Operation failed");
/// // Should be approximately [[1.0, 0.0], [0.0, -1.0]]
/// ```
#[allow(dead_code)]
pub fn signm<F>(a: &ArrayView2<F>) -> LinalgResult<Array2<F>>
where
    F: Float + NumAssign + Sum + One + Send + Sync + scirs2_core::ndarray::ScalarOperand + 'static,
{
    // By convention sign(0) = 0 here for the elements of a diagonal matrix.
    let zero = |x: F| x == F::zero();
    if a.nrows() == a.ncols() && a.indexed_iter().all(|((i, j), x)| i == j || zero(*x)) {
        validate_decomposition(a, "Matrix sign computation", true)?;
        return Ok(a.mapv(|x| if zero(x) { x } else { x.signum() }));
    }
    evaluate(a, kernel::signm)
}
