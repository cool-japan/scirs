//! Matrix-free operations for quantized tensors
//!
//! This module provides matrix-free operations for quantized tensors, enabling
//! efficient memory usage and computation for large models. It combines the benefits
//! of quantization (reduced memory footprint) with matrix-free operations (no need to
//! materialize large matrices).

use crate::error::{LinalgError, LinalgResult};
use crate::matrixfree::{LinearOperator, MatrixFreeOp};
use crate::quantization::conversions::fit_params;
use crate::quantization::simd::simd_quantized_matvec;
use crate::quantization::{
    dequantize_vector, quantize_matrix, quantize_vector, QuantizationMethod, QuantizationParams,
};
use scirs2_core::ndarray::ScalarOperand;
use scirs2_core::ndarray::{Array1, ArrayView1, ArrayView2};
use scirs2_core::numeric::{AsPrimitive, Float, FromPrimitive, NumAssign, One, Zero};
use std::collections::HashMap;
use std::fmt::Debug;
use std::iter::Sum;
use std::sync::Arc;

/// Type alias for the matrix-vector product function
pub type MatVecFn<F> = Arc<dyn Fn(&ArrayView1<F>) -> LinalgResult<Array1<F>> + Send + Sync>;

/// A matrix-free operator that represents a quantized matrix
pub struct QuantizedMatrixFreeOp<F>
where
    F: Float + NumAssign + Zero + Sum + One + ScalarOperand + Send + Sync + Debug + 'static,
{
    /// The shape of the matrix (rows, columns)
    shape: (usize, usize),

    /// The quantization parameters
    params: QuantizationParams,

    /// Matrix application function that doesn't require storing the full matrix
    op_fn: MatVecFn<F>,

    /// Flag indicating whether the operator is symmetric
    symmetric: bool,

    /// Flag indicating whether the operator is positive definite
    positive_definite: bool,
}

impl<F> QuantizedMatrixFreeOp<F>
where
    F: Float
        + NumAssign
        + Zero
        + Sum
        + One
        + ScalarOperand
        + Send
        + Sync
        + Debug
        + FromPrimitive
        + AsPrimitive<f32>
        + 'static,
    f32: AsPrimitive<F>,
{
    /// Create a new quantized matrix-free operator from a function
    ///
    /// This allows direct specification of how the operator acts on vectors
    /// without materializing the quantized matrix.
    ///
    /// # Arguments
    ///
    /// * `rows` - Number of rows in the matrix
    /// * `cols` - Number of columns in the matrix
    /// * `bits` - Bit width for quantization
    /// * `method` - Quantization method
    /// * `op_fn` - Function that implements the matrix-vector product in the quantized domain
    ///
    /// # Returns
    ///
    /// A new `QuantizedMatrixFreeOp` instance
    pub fn new<O>(
        rows: usize,
        cols: usize,
        bits: u8,
        method: QuantizationMethod,
        op_fn: O,
    ) -> LinalgResult<Self>
    where
        O: Fn(&ArrayView1<F>) -> LinalgResult<Array1<F>> + Send + Sync + 'static,
    {
        // The operator does not say which values it holds; these stand for 0 to 1.
        let params = fit_params([0.0, 1.0].into_iter(), bits, method);

        Ok(QuantizedMatrixFreeOp {
            shape: (rows, cols),
            params,
            op_fn: Arc::new(op_fn),
            symmetric: false,
            positive_definite: false,
        })
    }

    /// Create a quantized matrix-free operator from an explicit matrix
    ///
    /// This quantizes the matrix and creates a matrix-free operator that
    /// applies the quantized matrix without materializing it for each operation.
    ///
    /// # Arguments
    ///
    /// * `matrix` - Matrix to quantize
    /// * `bits` - Bit width for quantization
    /// * `method` - Quantization method
    ///
    /// # Returns
    ///
    /// A new `QuantizedMatrixFreeOp` instance
    pub fn frommatrix(
        matrix: &ArrayView2<F>,
        bits: u8,
        method: QuantizationMethod,
    ) -> LinalgResult<Self> {
        let shape = matrix.dim();
        let (quantized, params) = quantize_matrix(matrix, bits, method);
        let op_params = params.clone();
        let op_fn = move |x: &ArrayView1<F>| -> LinalgResult<Array1<F>> {
            let x = x.mapv(|v| v.as_());
            Ok(simd_quantized_matvec(&quantized, &op_params, &x.view())?.mapv(|v| v.as_()))
        };
        let symmetric = method == QuantizationMethod::Symmetric && ismatrix_symmetric(matrix);

        Ok(QuantizedMatrixFreeOp {
            shape,
            params,
            op_fn: Arc::new(op_fn),
            symmetric,
            positive_definite: false, // We can't reliably detect this from the matrix
        })
    }

    /// Mark the operator as symmetric
    ///
    /// # Returns
    ///
    /// Self with the symmetric flag set to true
    pub fn symmetric(mut self) -> Self {
        if self.shape.0 != self.shape.1 {
            panic!("Only square operators can be symmetric");
        }
        self.symmetric = true;
        self
    }

    /// Mark the operator as positive definite
    ///
    /// # Returns
    ///
    /// Self with the positive_definite flag set to true
    pub fn positive_definite(mut self) -> Self {
        if !self.symmetric {
            panic!("Only symmetric operators can be positive definite");
        }
        self.positive_definite = true;
        self
    }

    /// Get the quantization parameters
    pub fn params(&self) -> &QuantizationParams {
        &self.params
    }

    /// Create a memory-efficient operator for block-diagonal matrices
    ///
    /// This is particularly useful for large models with block structure,
    /// as it avoids materializing the full matrix.
    ///
    /// # Arguments
    ///
    /// * `blocks` - A vector of smaller matrices to place on the diagonal
    /// * `bits` - Bit width for quantization
    /// * `method` - Quantization method
    ///
    /// # Returns
    ///
    /// A new `QuantizedMatrixFreeOp` instance
    pub fn block_diagonal(
        blocks: Vec<ArrayView2<F>>,
        bits: u8,
        method: QuantizationMethod,
    ) -> LinalgResult<Self> {
        if blocks.is_empty() {
            return Err(LinalgError::ValueError("Empty blocks vector".to_string()));
        }
        let total_rows = blocks.iter().map(|b| b.nrows()).sum();
        let total_cols = blocks.iter().map(|b| b.ncols()).sum();
        let quantized: Vec<_> = blocks
            .iter()
            .map(|block| quantize_matrix(block, bits, method))
            .collect();

        // Parameters of all blocks together, for information: each has its own.
        let params = fit_params(
            blocks.iter().flat_map(|b| b.iter().map(|v| v.as_())),
            bits,
            method,
        );
        let op_fn = move |x: &ArrayView1<F>| -> LinalgResult<Array1<F>> {
            if x.len() != total_cols {
                return Err(LinalgError::ShapeError(format!(
                    "Input vector has wrong length: expected {}, got {}",
                    total_cols,
                    x.len()
                )));
            }
            let x = x.mapv(|v| v.as_());
            let mut result = Vec::with_capacity(total_rows);
            let mut start = 0;
            for (block, block_params) in &quantized {
                let end = start + block.ncols();
                let part = x.slice(scirs2_core::ndarray::s![start..end]);
                let y = simd_quantized_matvec(block, block_params, &part)?;
                result.extend(y.iter().map(|v| -> F { v.as_() }));
                start = end;
            }
            Ok(Array1::from_vec(result))
        };
        let symmetric =
            method == QuantizationMethod::Symmetric && blocks.iter().all(ismatrix_symmetric);

        Ok(QuantizedMatrixFreeOp {
            shape: (total_rows, total_cols),
            params,
            op_fn: Arc::new(op_fn),
            symmetric,
            positive_definite: false,
        })
    }

    /// Create a memory-efficient operator for structured sparse matrices
    ///
    /// This is particularly useful for large sparse models, as it stores
    /// only the non-zero elements and their indices.
    ///
    /// # Arguments
    ///
    /// * `rows` - Number of rows in the matrix
    /// * `cols` - Number of columns in the matrix
    /// * `indices` - Pairs of (row, column) indices for non-zero elements
    /// * `values` - Values at the corresponding indices
    /// * `bits` - Bit width for quantization
    /// * `method` - Quantization method
    ///
    /// # Returns
    ///
    /// A new `QuantizedMatrixFreeOp` instance
    pub fn sparse(
        rows: usize,
        cols: usize,
        indices: Vec<(usize, usize)>,
        values: &ArrayView1<F>,
        bits: u8,
        method: QuantizationMethod,
    ) -> LinalgResult<Self> {
        if indices.len() != values.len() {
            return Err(LinalgError::ShapeError(
                "Indices and values must have the same length".to_string(),
            ));
        }

        // Validate indices
        for &(i, j) in &indices {
            if i >= rows || j >= cols {
                return Err(LinalgError::ShapeError(format!(
                    "Index ({i}, {j}) out of bounds for matrix of shape ({rows}, {cols})"
                )));
            }
        }

        let (quantized, params) = quantize_vector(values, bits, method);
        // Elements at the same place are added; a matrix is symmetric if the
        // sums are.
        let mut elements: HashMap<(usize, usize), F> = HashMap::with_capacity(indices.len());
        for (&place, &value) in indices.iter().zip(values) {
            *elements.entry(place).or_insert_with(F::zero) += value;
        }
        let symmetric = rows == cols
            && method == QuantizationMethod::Symmetric
            && elements.iter().all(|(&(i, j), &value)| {
                value == elements.get(&(j, i)).copied().unwrap_or_else(F::zero)
            });

        let op_params = params.clone();
        let op_fn = move |x: &ArrayView1<F>| -> LinalgResult<Array1<F>> {
            if x.len() != cols {
                return Err(LinalgError::ShapeError(format!(
                    "Input vector has wrong length: expected {}, got {}",
                    cols,
                    x.len()
                )));
            }
            let mut result = Array1::<f32>::zeros(rows);
            let values = dequantize_vector(&quantized, &op_params);
            for (&(i, j), value) in indices.iter().zip(&values) {
                let xj: f32 = x[j].as_();
                result[i] += value * xj;
            }
            Ok(result.mapv(|v| v.as_()))
        };

        Ok(QuantizedMatrixFreeOp {
            shape: (rows, cols),
            params,
            op_fn: Arc::new(op_fn),
            symmetric,
            positive_definite: false,
        })
    }

    /// Create a memory-efficient operator for a banded matrix
    ///
    /// This is particularly useful for banded matrices like tridiagonal
    /// or pentadiagonal matrices, as it stores only the bands.
    ///
    /// # Arguments
    ///
    /// * `n` - Size of the square matrix
    /// * `bands` - Vector of (offset, band_values) pairs, where offset is the diagonal offset
    ///   (0 for main diagonal, 1 for first super-diagonal, -1 for first sub-diagonal)
    /// * `bits` - Bit width for quantization
    /// * `method` - Quantization method
    ///
    /// # Returns
    ///
    /// A new `QuantizedMatrixFreeOp` instance
    pub fn banded(
        n: usize,
        bands: Vec<(isize, ArrayView1<F>)>,
        bits: u8,
        method: QuantizationMethod,
    ) -> LinalgResult<Self> {
        for (offset, band) in &bands {
            let expected_len = n.checked_sub(offset.unsigned_abs()).ok_or_else(|| {
                LinalgError::ShapeError(format!(
                    "Band with offset {offset} lies outside of a matrix of order {n}"
                ))
            })?;
            if band.len() != expected_len {
                return Err(LinalgError::ShapeError(format!(
                    "Band with offset {} should have length {}, got {}",
                    offset,
                    expected_len,
                    band.len()
                )));
            }
        }
        let quantized: Vec<_> = bands
            .iter()
            .map(|(offset, band)| {
                let (codes, band_params) = quantize_vector(band, bits, method);
                (*offset, codes, band_params)
            })
            .collect();
        // Parameters of all bands together, for information: each has its own.
        let params = fit_params(
            bands.iter().flat_map(|(_, b)| b.iter().map(|v| v.as_())),
            bits,
            method,
        );
        let symmetric = method == QuantizationMethod::Symmetric
            && bands.iter().all(|(offset, band)| {
                let zero = band.iter().all(|v| v.is_zero());
                zero || bands
                    .iter()
                    .any(|(other, mirrored)| *other == -*offset && mirrored == band)
            });

        let op_fn = move |x: &ArrayView1<F>| -> LinalgResult<Array1<F>> {
            if x.len() != n {
                return Err(LinalgError::ShapeError(format!(
                    "Input vector has wrong length: expected {}, got {}",
                    n,
                    x.len()
                )));
            }
            let mut result = Array1::<f32>::zeros(n);
            for (offset, codes, band_params) in &quantized {
                let (down, right) = if *offset >= 0 {
                    (0, offset.unsigned_abs())
                } else {
                    (offset.unsigned_abs(), 0)
                };
                let band = dequantize_vector(codes, band_params);
                for (i, value) in band.iter().enumerate() {
                    let xj: f32 = x[i + right].as_();
                    result[i + down] += value * xj;
                }
            }
            Ok(result.mapv(|v| v.as_()))
        };

        Ok(QuantizedMatrixFreeOp {
            shape: (n, n),
            params,
            op_fn: Arc::new(op_fn),
            symmetric,
            positive_definite: false,
        })
    }
}

impl<F> MatrixFreeOp<F> for QuantizedMatrixFreeOp<F>
where
    F: Float + NumAssign + Zero + Sum + One + ScalarOperand + Send + Sync + Debug + 'static,
{
    fn apply(&self, x: &ArrayView1<F>) -> LinalgResult<Array1<F>> {
        if x.len() != self.shape.1 {
            return Err(LinalgError::ShapeError(format!(
                "Input vector has wrong length: expected {}, got {}",
                self.shape.1,
                x.len()
            )));
        }
        (self.op_fn)(x)
    }

    fn nrows(&self) -> usize {
        self.shape.0
    }

    fn ncols(&self) -> usize {
        self.shape.1
    }

    fn is_symmetric(&self) -> bool {
        self.symmetric
    }

    fn is_positive_definite(&self) -> bool {
        self.positive_definite
    }
}

/// Convert a QuantizedMatrixFreeOp to a generic LinearOperator.
///
/// This is useful when you want to use the quantized operator with
/// algorithms that expect a LinearOperator.
///
/// [`LinearOperator`]'s closure signature (`Fn(&ArrayView1<F>) -> Array1<F>`)
/// cannot express fallibility, but the wrapped [`QuantizedMatrixFreeOp::apply`]
/// can fail (e.g. on a shape mismatch). Rather than silently returning a
/// zero vector on failure -- which is indistinguishable from a legitimate
/// null-space result to any downstream iterative solver (CG/GMRES/...) built
/// on top of the returned operator -- this function also returns a shared
/// flag that is set whenever `apply` fails internally, so callers can check
/// it after running their solver.
///
/// # Arguments
///
/// * `op` - The quantized matrix-free operator
///
/// # Returns
///
/// A tuple `(linear_operator, apply_failed)`: `linear_operator` wraps the
/// quantized operator, and `apply_failed` is set to `true` (and the failure
/// is also logged) the first time an internal `apply` call fails.
#[allow(dead_code)]
pub fn quantized_to_linear_operator<F>(
    op: &QuantizedMatrixFreeOp<F>,
) -> (LinearOperator<F>, Arc<std::sync::atomic::AtomicBool>)
where
    F: Float + NumAssign + Zero + Sum + One + ScalarOperand + Send + Sync + Debug + 'static,
{
    let rows = op.nrows();
    let cols = op.ncols();
    let is_symmetric = op.is_symmetric();
    let is_positive_definite = op.is_positive_definite();

    // We need to clone op.op_fn, but can't directly due to the trait bound
    // So we create a new closure that delegates to the original
    let op_clone = op.clone();
    let apply_failed = Arc::new(std::sync::atomic::AtomicBool::new(false));
    let failed_flag = Arc::clone(&apply_failed);
    let failed_flag2 = Arc::clone(&apply_failed);

    let linear_op = if rows == cols {
        LinearOperator::new(rows, move |x: &ArrayView1<F>| match op_clone.apply(x) {
            Ok(result) => result,
            Err(e) => {
                eprintln!(
                    "Warning: quantized_to_linear_operator: apply() failed ({e}); \
                     returning a zero vector, which is NOT a valid result -- check the \
                     `apply_failed` flag returned alongside this operator."
                );
                failed_flag.store(true, std::sync::atomic::Ordering::Relaxed);
                Array1::zeros(rows)
            }
        })
    } else {
        LinearOperator::new_rectangular(rows, cols, move |x: &ArrayView1<F>| {
            match op_clone.apply(x) {
                Ok(result) => result,
                Err(e) => {
                    eprintln!(
                        "Warning: quantized_to_linear_operator: apply() failed ({e}); \
                         returning a zero vector, which is NOT a valid result -- check the \
                         `apply_failed` flag returned alongside this operator."
                    );
                    failed_flag2.store(true, std::sync::atomic::Ordering::Relaxed);
                    Array1::zeros(rows)
                }
            }
        })
    };

    // Add flags if applicable
    let linear_op = if is_symmetric {
        let linear_op = linear_op.symmetric();
        if is_positive_definite {
            linear_op.positive_definite()
        } else {
            linear_op
        }
    } else {
        linear_op
    };

    (linear_op, apply_failed)
}

// Add clone support to QuantizedMatrixFreeOp
impl<F> Clone for QuantizedMatrixFreeOp<F>
where
    F: Float + NumAssign + Zero + Sum + One + ScalarOperand + Send + Sync + Debug + 'static,
{
    fn clone(&self) -> Self {
        QuantizedMatrixFreeOp {
            shape: self.shape,
            params: self.params.clone(),
            op_fn: Arc::clone(&self.op_fn),
            symmetric: self.symmetric,
            positive_definite: self.positive_definite,
        }
    }
}

/// Check if a matrix is symmetric
#[allow(dead_code)]
fn ismatrix_symmetric<F>(matrix: &ArrayView2<F>) -> bool
where
    F: Float + PartialEq,
{
    let (rows, cols) = matrix.dim();
    if rows != cols {
        return false;
    }

    for i in 0..rows {
        for j in i + 1..cols {
            if matrix[[i, j]] != matrix[[j, i]] {
                return false;
            }
        }
    }

    true
}

#[cfg(test)]
mod tests {
    use super::*;
    use approx::assert_relative_eq;
    use scirs2_core::ndarray::array;

    #[test]
    fn test_quantizedmatrix_free_op_frommatrix() {
        // Create a test matrix
        let matrix = array![[1.0f32, 2.0, 3.0], [4.0, 5.0, 6.0], [7.0, 8.0, 9.0]];

        // Create a quantized matrix-free operator
        let op =
            QuantizedMatrixFreeOp::frommatrix(&matrix.view(), 8, QuantizationMethod::Symmetric)
                .expect("Operation failed");

        // Apply to a vector
        let x = array![1.0f32, 2.0, 3.0];
        let y = op.apply(&x.view()).expect("Operation failed");

        // Compute expected result with regular matrix multiplication
        let expected = matrix.dot(&x);

        // Check that the results are close
        assert_eq!(y.len(), expected.len());
        for i in 0..y.len() {
            assert_relative_eq!(y[i], expected[i], epsilon = 1.0);
        }
    }

    #[test]
    fn test_quantizedmatrix_free_op_block_diagonal() {
        // Create test matrices for the blocks
        let block1 = array![[1.0f32, 2.0], [3.0, 4.0]];

        let block2 = array![[5.0f32]];

        // Create a block-diagonal operator
        let op = QuantizedMatrixFreeOp::block_diagonal(
            vec![block1.view(), block2.view()],
            8,
            QuantizationMethod::Symmetric,
        )
        .expect("Operation failed");

        // Apply to a vector
        let x = array![1.0f32, 2.0, 3.0];
        let y = op.apply(&x.view()).expect("Operation failed");

        // Expected result would be:
        // [ block1[0,0]*x[0] + block1[0,1]*x[1], block1[1,0]*x[0] + block1[1,1]*x[1], block2[0,0]*x[2] ]
        // = [ 1.0*1.0 + 2.0*2.0, 3.0*1.0 + 4.0*2.0, 5.0*3.0 ]
        // = [ 5.0, 11.0, 15.0 ]
        let expected = array![5.0f32, 11.0, 15.0];

        assert_eq!(y.len(), expected.len());
        for i in 0..y.len() {
            assert_relative_eq!(y[i], expected[i], epsilon = 1.0);
        }
    }

    #[test]
    fn test_quantizedmatrix_free_op_sparse() {
        // Create a sparse matrix:
        // [ 1.0 0.0 2.0 ]
        // [ 0.0 3.0 0.0 ]
        // [ 4.0 0.0 5.0 ]
        let indices = vec![(0, 0), (0, 2), (1, 1), (2, 0), (2, 2)];
        let values = array![1.0f32, 2.0, 3.0, 4.0, 5.0];

        let op = QuantizedMatrixFreeOp::sparse(
            3,
            3,
            indices,
            &values.view(),
            8,
            QuantizationMethod::Symmetric,
        )
        .expect("Operation failed");

        // Apply to a vector
        let x = array![1.0f32, 2.0, 3.0];
        let y = op.apply(&x.view()).expect("Operation failed");

        // Expected result:
        // [ 1.0*1.0 + 0.0*2.0 + 2.0*3.0, 0.0*1.0 + 3.0*2.0 + 0.0*3.0, 4.0*1.0 + 0.0*2.0 + 5.0*3.0 ]
        // = [ 1.0 + 6.0, 6.0, 4.0 + 15.0 ]
        // = [ 7.0, 6.0, 19.0 ]
        let expected = array![7.0f32, 6.0, 19.0];

        assert_eq!(y.len(), expected.len());
        for i in 0..y.len() {
            assert_relative_eq!(y[i], expected[i], epsilon = 1.0);
        }
    }

    #[test]
    fn test_quantizedmatrix_free_op_banded() {
        // Create a tridiagonal matrix:
        // [ 2.0 1.0 0.0 ]
        // [ 1.0 3.0 1.0 ]
        // [ 0.0 1.0 4.0 ]

        let main_diag = array![2.0f32, 3.0, 4.0];
        let super_diag = array![1.0f32, 1.0];
        let sub_diag = array![1.0f32, 1.0];

        let bands = vec![
            (0, main_diag.view()),
            (1, super_diag.view()),
            (-1, sub_diag.view()),
        ];

        let op = QuantizedMatrixFreeOp::banded(3, bands, 8, QuantizationMethod::Symmetric)
            .expect("Operation failed");

        // Apply to a vector
        let x = array![1.0f32, 2.0, 3.0];
        let y = op.apply(&x.view()).expect("Operation failed");

        // Expected result:
        // [ 2.0*1.0 + 1.0*2.0, 1.0*1.0 + 3.0*2.0 + 1.0*3.0, 1.0*2.0 + 4.0*3.0 ]
        // = [ 2.0 + 2.0, 1.0 + 6.0 + 3.0, 2.0 + 12.0 ]
        // = [ 4.0, 10.0, 14.0 ]
        let expected = array![4.0f32, 10.0, 14.0];

        assert_eq!(y.len(), expected.len());
        for i in 0..y.len() {
            assert_relative_eq!(y[i], expected[i], epsilon = 1.0);
        }
    }

    #[test]
    fn test_quantized_to_linear_operator() {
        // Create a test matrix
        let matrix = array![[1.0f32, 2.0], [2.0, 3.0]];

        // Create a symmetric quantized matrix-free operator
        let quantized_op =
            QuantizedMatrixFreeOp::frommatrix(&matrix.view(), 8, QuantizationMethod::Symmetric)
                .expect("Operation failed")
                .symmetric()
                .positive_definite();

        // Convert to a LinearOperator
        let (linear_op, apply_failed) = quantized_to_linear_operator(&quantized_op);

        // Check that properties are preserved
        assert_eq!(linear_op.nrows(), quantized_op.nrows());
        assert_eq!(linear_op.ncols(), quantized_op.ncols());
        assert_eq!(linear_op.is_symmetric(), quantized_op.is_symmetric());
        assert_eq!(
            linear_op.is_positive_definite(),
            quantized_op.is_positive_definite()
        );

        // Apply to a vector and check results
        let x = array![1.0f32, 2.0];
        let y_quantized = quantized_op.apply(&x.view()).expect("Operation failed");
        let y_linear = linear_op.apply(&x.view()).expect("Operation failed");

        assert_eq!(y_quantized.len(), y_linear.len());
        for i in 0..y_quantized.len() {
            assert_relative_eq!(y_quantized[i], y_linear[i], epsilon = 1e-6);
        }
        assert!(
            !apply_failed.load(std::sync::atomic::Ordering::Relaxed),
            "a well-formed apply() call must not trip the failure flag"
        );
    }

    #[test]
    fn test_quantized_to_linear_operator_flags_apply_failure() {
        // Construct an operator whose `apply` deliberately fails (standing
        // in for e.g. a dequantization error) even for a correctly-shaped
        // input, so we exercise the *inner* operator's failure path rather
        // than `LinearOperator::apply`'s own (redundant) shape check.
        // Before this fix, such a failure was silently turned into a zero
        // vector with no way for any caller to detect it at all.
        let quantized_op = QuantizedMatrixFreeOp::<f32>::new(
            2,
            2,
            8,
            QuantizationMethod::Symmetric,
            |_x: &ArrayView1<f32>| {
                Err(LinalgError::ComputationError(
                    "simulated dequantization failure".to_string(),
                ))
            },
        )
        .expect("Operation failed");

        let (linear_op, apply_failed) = quantized_to_linear_operator(&quantized_op);

        let x = array![1.0f32, 2.0];
        let y = linear_op
            .apply(&x.view())
            .expect("LinearOperator::apply itself only checks shape, not the inner op");
        assert_eq!(y, Array1::<f32>::zeros(2));
        assert!(
            apply_failed.load(std::sync::atomic::Ordering::Relaxed),
            "apply_failed must be set after the wrapped operator's apply() call failed"
        );
    }
}
