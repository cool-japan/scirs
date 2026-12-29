use crate::op::{ComputeContext, GradientContext, Op, OpError};
use crate::tensor::Tensor;
use crate::tensor_ops::advanced_decompositions::compute_svd_jacobi;
use crate::tensor_ops::matrix_calculus::{self, MatrixFnKind, MatrixFnVjpOp};
use crate::Float;
use scirs2_core::ndarray::{Array2, ArrayView2, Ix2};
use scirs2_core::numeric::FromPrimitive;

/// Matrix inverse operation
pub struct MatrixInverseOp;

impl<F: Float> Op<F> for MatrixInverseOp {
    fn compute(&self, ctx: &mut ComputeContext<F>) -> Result<(), OpError> {
        let input = ctx.input(0);

        // Get input as ndarray
        let input_array = input.view();
        let shape = input_array.shape();

        if shape.len() != 2 || shape[0] != shape[1] {
            return Err(OpError::IncompatibleShape(
                "Matrix inverse requires square matrix".into(),
            ));
        }

        let n = shape[0];

        let input_2d = input_array
            .into_dimensionality::<Ix2>()
            .map_err(|_| OpError::IncompatibleShape("Failed to convert to 2D".into()))?;

        // Compute inverse using Gauss-Jordan elimination
        let inv = matrix_calculus::inverse(&input_2d)?;

        // No need to reshape, just use the computed inverse directly
        // but make a deep copy of it to ensure we have a clean array
        let output_inv = inv.to_owned();

        // Verify shape before output
        assert_eq!(output_inv.shape(), &[n, n]);

        // Append the array as output
        ctx.append_output(output_inv.into_dyn());

        Ok(())
    }

    fn grad(&self, ctx: &mut GradientContext<F>) {
        // -A^{-T} @ grad_output @ A^{-T}, as nodes: the values are known only at the evaluation
        let inverse = *ctx.output();
        let gy = *ctx.output_grad();
        let transposed = crate::tensor_ops::transpose(inverse, &[1, 0]);
        let product = crate::tensor_ops::matmul(transposed, gy);
        let gx = crate::tensor_ops::neg(crate::tensor_ops::matmul(product, transposed));
        ctx.append_input_grad(0, Some(gx));
    }
}

/// Matrix pseudo-inverse (Moore-Penrose) operation
pub struct PseudoInverseOp;

impl<F: Float> Op<F> for PseudoInverseOp {
    fn compute(&self, ctx: &mut ComputeContext<F>) -> Result<(), OpError> {
        let input = ctx.input(0);
        let input_2d = input
            .view()
            .into_dimensionality::<Ix2>()
            .map_err(|_| OpError::IncompatibleShape("Failed to convert to 2D".into()))?;

        // Compute pseudo-inverse using SVD
        let pinv = compute_pseudo_inverse(&input_2d)?;

        ctx.append_output(pinv.into_dyn());
        Ok(())
    }

    fn grad(&self, ctx: &mut GradientContext<F>) {
        // Golub-Pereyra derivative of the Moore-Penrose pseudo-inverse.
        let a = *ctx.input(0);
        let p = *ctx.output();
        let gy = *ctx.output_grad();
        let g = ctx.graph();
        let gx = Tensor::builder(g)
            .append_input(a, false)
            .append_input(p, false)
            .append_input(gy, false)
            .build(PseudoInverseVjpOp);
        ctx.append_input_grad(0, Some(gx));
    }
}

/// Backward node of [`PseudoInverseOp`].
///
/// Inputs are `(A, P, gy)` with `P = A⁺` (taken from the forward output rather than
/// recomputed) and `gy` the cotangent of `P`.
///
/// Differentiating the Moore-Penrose conditions (Golub & Pereyra, 1973) gives
///
/// ```text
///   dA⁺ = -A⁺ dA A⁺ + A⁺ A⁺ᵀ dAᵀ (I - A A⁺) + (I - A⁺ A) dAᵀ A⁺ᵀ A⁺
/// ```
///
/// and taking the adjoint of each term against `gy` yields
///
/// ```text
///   Ā = -Pᵀ gy Pᵀ + (I_m - A P) gyᵀ P Pᵀ + Pᵀ P gyᵀ (I_n - P A)
/// ```
///
/// The last two terms are the *range* and *null-space* corrections; they vanish when `A`
/// is square and invertible, where the rule correctly collapses to the matrix-inverse VJP
/// `-A⁻ᵀ gy A⁻ᵀ`.
///
/// The previous implementation used
/// `PᵀP gy Aᵀ Pᵀ` and `Pᵀ Aᵀ gy Pᵀᵀ Pᵀ` for those two corrections. Neither is the adjoint
/// of anything in the expression above, and neither vanishes for an invertible `A`: on a
/// 3x3 symmetric positive definite matrix the reported gradient was
/// `+0.0344` where the true value is `-0.0473`.
pub struct PseudoInverseVjpOp;

/// The formula of [`PseudoInverseVjpOp`]
pub(crate) fn pseudo_inverse_vjp<F: Float>(
    a: &ArrayView2<F>,
    p: &ArrayView2<F>,
    gy: &ArrayView2<F>,
) -> Result<Array2<F>, OpError> {
    let m = a.nrows();
    let n = a.ncols();
    if p.nrows() != n || p.ncols() != m {
        return Err(OpError::IncompatibleShape(
            "pseudo-inverse backward: A+ does not have the transposed shape of A".into(),
        ));
    }
    if gy.shape() != p.shape() {
        return Err(OpError::IncompatibleShape(
            "pseudo-inverse backward: cotangent shape does not match A+".into(),
        ));
    }

    let pt = p.t();
    let gyt = gy.t();

    let term1 = pt.dot(gy).dot(&pt).mapv(|v| -v);

    // (I_m - A P) gyᵀ P Pᵀ
    let range_projector = Array2::<F>::eye(m) - a.dot(p);
    let term2 = range_projector.dot(&gyt).dot(p).dot(&pt);

    // Pᵀ P gyᵀ (I_n - P A)
    let null_projector = Array2::<F>::eye(n) - p.dot(a);
    let term3 = pt.dot(p).dot(&gyt).dot(&null_projector);

    Ok(term1 + term2 + term3)
}

impl<F: Float> Op<F> for PseudoInverseVjpOp {
    fn compute(&self, ctx: &mut ComputeContext<F>) -> Result<(), OpError> {
        let a_in = ctx.input(0);
        let p_in = ctx.input(1);
        let gy_in = ctx.input(2);

        let a = a_in.view().into_dimensionality::<Ix2>().map_err(|_| {
            OpError::IncompatibleShape("pseudo-inverse backward: A is not 2-D".into())
        })?;
        let p = p_in.view().into_dimensionality::<Ix2>().map_err(|_| {
            OpError::IncompatibleShape("pseudo-inverse backward: A+ is not 2-D".into())
        })?;
        let gy = gy_in.view().into_dimensionality::<Ix2>().map_err(|_| {
            OpError::IncompatibleShape("pseudo-inverse backward: cotangent is not 2-D".into())
        })?;

        let grad = pseudo_inverse_vjp(&a, &p, &gy)?;
        ctx.append_output(grad.into_dyn());
        Ok(())
    }

    fn grad(&self, ctx: &mut GradientContext<F>) {
        matrix_calculus::append_unsupported_grad(
            ctx,
            "pseudo-inverse: second-order differentiation is not implemented".into(),
        );
    }
}

/// Matrix determinant for larger matrices
pub struct GeneralDeterminantOp;

impl<F: Float + scirs2_core::ndarray::ScalarOperand> Op<F> for GeneralDeterminantOp {
    fn compute(&self, ctx: &mut ComputeContext<F>) -> Result<(), OpError> {
        let input = ctx.input(0);

        // Get input as ndarray
        let input_view = input.view();
        let shape = input_view.shape().to_vec(); // Clone the shape

        if shape.len() != 2 || shape[0] != shape[1] {
            return Err(OpError::IncompatibleShape(
                "Determinant requires square matrix".into(),
            ));
        }

        let input_2d = input_view
            .clone()
            .into_dimensionality::<Ix2>()
            .map_err(|_| OpError::IncompatibleShape("Failed to convert to 2D".into()))?;

        let det = compute_determinant_lu(&input_2d)?;

        // Create a scalar (0-dimensional) array with the determinant value
        // Use explicit arr0 to ensure we get a 0-dimensional array
        let det_array = scirs2_core::ndarray::arr0(det);

        // Verify the shape to make sure we're creating a scalar
        assert_eq!(det_array.ndim(), 0);

        // Output the determinant as a 0-dimensional array
        ctx.append_output(det_array.into_dyn());
        Ok(())
    }

    fn grad(&self, ctx: &mut GradientContext<F>) {
        // d det(A) / dA = det(A) * A^{-T}, so the VJP for an upstream scalar cotangent
        // `gy` is `gy * det(A) * A^{-T}`.
        //
        // Built lazily out of graph ops.  The previous implementation evaluated `gy`,
        // `det(A)` and `A` during graph construction and baked a constant tensor into the
        // graph: that collapses the tape (no second derivative), needs every placeholder
        // to already be fed, and indexed the 0-d determinant output with `[[0]]`, which
        // panics with "Attempted to index with [0] in array with 0 axes".
        let input = ctx.input(0);
        let output = ctx.output();
        let gy = ctx.output_grad();

        let inv_a = crate::tensor_ops::matrix_inverse(input);
        let inv_a_t = crate::tensor_ops::transpose(inv_a, &[1, 0]);
        let scaled = crate::tensor_ops::mul(gy, output);
        ctx.append_input_grad(0, Some(crate::tensor_ops::mul(scaled, inv_a_t)));
    }
}

// Helper functions

/// `V S⁺ Uᵀ` from the singular value decomposition. Singular values below the largest one times the
/// larger dimension times the rounding unit count as zero, as in NumPy's `matrix_rank`.
pub(crate) fn compute_pseudo_inverse<F: Float>(
    matrix: &ArrayView2<F>,
) -> Result<Array2<F>, OpError> {
    let (u, sigma, vt) = compute_svd_jacobi(matrix, false)?;
    let size = F::from(matrix.nrows().max(matrix.ncols())).unwrap_or_else(F::one);
    let bound = sigma.first().copied().unwrap_or_else(F::zero) * size * F::epsilon();
    let mut v = vt.reversed_axes();
    for (mut column, &value) in v.columns_mut().into_iter().zip(&sigma) {
        let factor = if value > bound {
            F::one() / value
        } else {
            F::zero()
        };
        column.mapv_inplace(|x| x * factor);
    }
    Ok(v.dot(&u.t()))
}

#[allow(dead_code)]
fn compute_determinant_lu<F: Float>(matrix: &ArrayView2<F>) -> Result<F, OpError> {
    let n = matrix.shape()[0];
    let mut a = matrix.to_owned();
    let mut det = F::one();
    let mut swaps = 0;

    // LU decomposition with partial pivoting
    for k in 0..n {
        // Find pivot
        let mut max_row = k;
        for i in (k + 1)..n {
            if a[[i, k]].abs() > a[[max_row, k]].abs() {
                max_row = i;
            }
        }

        if a[[max_row, k]] == F::zero() {
            return Ok(F::zero()); // Singular matrix
        }

        // Swap rows
        if max_row != k {
            for j in k..n {
                a.swap((k, j), (max_row, j));
            }
            swaps += 1;
        }

        // Eliminate
        for i in (k + 1)..n {
            let factor = a[[i, k]] / a[[k, k]];
            for j in (k + 1)..n {
                a[[i, j]] = a[[i, j]] - factor * a[[k, j]];
            }
        }

        det *= a[[k, k]];
    }

    // Account for row swaps
    if swaps % 2 == 1 {
        det = -det;
    }

    Ok(det)
}

/// Matrix exponential, the same function as `matrix_exp`
pub struct MatrixExp2Op;

impl<F: Float + scirs2_core::ndarray::ScalarOperand + FromPrimitive> Op<F> for MatrixExp2Op {
    fn compute(&self, ctx: &mut ComputeContext<F>) -> Result<(), OpError> {
        let input = ctx.input(0);
        let shape = input.shape();

        if shape.len() != 2 || shape[0] != shape[1] {
            return Err(OpError::IncompatibleShape(
                "Matrix exponential requires square matrix".into(),
            ));
        }

        let input_2d = input
            .view()
            .into_dimensionality::<Ix2>()
            .map_err(|_| OpError::IncompatibleShape("Failed to convert to 2D".into()))?;

        let result = matrix_calculus::expm(&input_2d)?;
        ctx.append_output(result.into_dyn());
        Ok(())
    }

    fn grad(&self, ctx: &mut GradientContext<F>) {
        append_matrix_exp_grad(ctx);
    }
}

/// Matrix exponential, the same function as `matrix_exp`
pub struct MatrixExp3Op;

impl<F: Float + scirs2_core::ndarray::ScalarOperand + FromPrimitive> Op<F> for MatrixExp3Op {
    fn compute(&self, ctx: &mut ComputeContext<F>) -> Result<(), OpError> {
        let input = ctx.input(0);
        let shape = input.shape();

        if shape.len() != 2 || shape[0] != shape[1] {
            return Err(OpError::IncompatibleShape(
                "Matrix exponential requires square matrix".into(),
            ));
        }

        let input_2d = input
            .view()
            .into_dimensionality::<Ix2>()
            .map_err(|_| OpError::IncompatibleShape("Failed to convert to 2D".into()))?;

        let result = matrix_calculus::expm(&input_2d)?;
        ctx.append_output(result.into_dyn());
        Ok(())
    }

    fn grad(&self, ctx: &mut GradientContext<F>) {
        append_matrix_exp_grad(ctx);
    }
}

/// Backward rule shared by [`MatrixExp2Op`] and [`MatrixExp3Op`].
///
/// Both compute `exp(A)`, so both have the same VJP:
/// the adjoint of the Fréchet derivative of `exp` at `A` applied to the output cotangent,
/// evaluated as the top-right block of `exp([[Aᵀ, gy], [0, Aᵀ]])`.
///
/// The node is built lazily instead of evaluated here. The previous code called
/// `eval` on the input, the output *and* the cotangent, threw all three results away, and
/// returned the cotangent unchanged — so `d expm(A) / dA` was the identity.
fn append_matrix_exp_grad<F: Float>(ctx: &mut GradientContext<F>) {
    let a = *ctx.input(0);
    let gy = *ctx.output_grad();
    let g = ctx.graph();
    let gx = Tensor::builder(g)
        .append_input(a, false)
        .append_input(gy, false)
        .build(MatrixFnVjpOp {
            kind: MatrixFnKind::Exp,
        });
    ctx.append_input_grad(0, Some(gx));
}

// Public API functions
#[allow(dead_code)]
pub fn matrix_inverse<'g, F: Float>(matrix: &Tensor<'g, F>) -> Tensor<'g, F> {
    let g = matrix.graph();

    // Get the shape tensor from the input
    let matrixshape = crate::tensor_ops::shape(matrix);

    // Build the tensor with shape information
    Tensor::builder(g)
        .append_input(matrix, false)
        .setshape(&matrixshape)
        .build(MatrixInverseOp)
}

#[allow(dead_code)]
pub fn pseudo_inverse<'g, F: Float>(matrix: &Tensor<'g, F>) -> Tensor<'g, F> {
    Tensor::builder(matrix.graph())
        .append_input(matrix, false)
        .build(PseudoInverseOp)
}

#[allow(dead_code)]
pub fn determinant<'g, F: Float + scirs2_core::ndarray::ScalarOperand>(
    matrix: &Tensor<'g, F>,
) -> Tensor<'g, F> {
    let g = matrix.graph();

    // For determinant, we're creating a scalar output (0-dimensional tensor)
    // We'll use zeros(0) to create a scalar tensor shape
    let scalarshape = crate::tensor_ops::zeros(&[0], g);

    Tensor::builder(g)
        .append_input(matrix, false)
        .setshape(&scalarshape)
        .build(GeneralDeterminantOp)
}

/// Matrix exponential, the same function as `matrix_exp`
#[allow(dead_code)]
pub fn expm2<'g, F: Float + scirs2_core::ndarray::ScalarOperand + FromPrimitive>(
    matrix: &Tensor<'g, F>,
) -> Tensor<'g, F> {
    let g = matrix.graph();
    let matrixshape = crate::tensor_ops::shape(matrix);

    Tensor::builder(g)
        .append_input(matrix, false)
        .setshape(&matrixshape)
        .build(MatrixExp2Op)
}

/// Matrix exponential, the same function as `matrix_exp`
#[allow(dead_code)]
pub fn expm3<'g, F: Float + scirs2_core::ndarray::ScalarOperand + FromPrimitive>(
    matrix: &Tensor<'g, F>,
) -> Tensor<'g, F> {
    let g = matrix.graph();
    let matrixshape = crate::tensor_ops::shape(matrix);

    Tensor::builder(g)
        .append_input(matrix, false)
        .setshape(&matrixshape)
        .build(MatrixExp3Op)
}
