use crate::op::{ComputeContext, GradientContext, Op, OpError};
use crate::tensor::Tensor;
use crate::Float;
use scirs2_core::ndarray::{Array2, ArrayView2, Axis, Ix2};

/// The largest sum of absolute values: over the columns (the 1-norm) or over the rows (the
/// infinity-norm) of a matrix.
struct LargestSumNormOp {
    /// The axis that numbers the sums: 1 for the 1-norm, 0 for the infinity-norm.
    axis: usize,
}

fn matrix_of<'a, F: Float>(
    input: &'a crate::ndarray_ext::NdArrayView<'_, F>,
) -> Result<ArrayView2<'a, F>, OpError> {
    input
        .view()
        .into_dimensionality::<Ix2>()
        .map_err(|_| OpError::IncompatibleShape("The norm requires a 2D matrix".into()))
}

/// The number of the first largest sum and its value. A sum that is not a number is the largest.
fn largest_sum<F: Float>(matrix: &ArrayView2<F>, axis: usize) -> (usize, F) {
    let mut largest = (0, F::zero());
    for (i, line) in matrix.axis_iter(Axis(axis)).enumerate() {
        let sum = line.iter().fold(F::zero(), |sum, x| sum + x.abs());
        if sum.is_nan() {
            return (i, sum);
        }
        if sum > largest.1 {
            largest = (i, sum);
        }
    }
    largest
}

impl<F: Float> Op<F> for LargestSumNormOp {
    fn name(&self) -> &'static str {
        if self.axis == 1 {
            "Matrix1Norm"
        } else {
            "MatrixInfNorm"
        }
    }

    fn compute(&self, ctx: &mut ComputeContext<F>) -> Result<(), OpError> {
        let input = ctx.input(0);
        let (_, norm) = largest_sum(&matrix_of(&input)?, self.axis);
        ctx.append_output(scirs2_core::ndarray::arr0(norm).into_dyn());
        Ok(())
    }

    fn grad(&self, ctx: &mut GradientContext<F>) {
        // A node of its own: the values of the inputs are known only when the graph is evaluated.
        let x = *ctx.input(0);
        let gy = *ctx.output_grad();
        let gx = Tensor::builder(ctx.graph())
            .append_input(x, false)
            .append_input(gy, false)
            .build(LargestSumNormBackwardOp { axis: self.axis });
        ctx.append_input_grad(0, Some(gx));
    }
}

/// Backward node of [`LargestSumNormOp`]: the signs of the elements in the largest sum.
struct LargestSumNormBackwardOp {
    axis: usize,
}

impl<F: Float> Op<F> for LargestSumNormBackwardOp {
    fn name(&self) -> &'static str {
        "MatrixNormBackward"
    }

    fn compute(&self, ctx: &mut ComputeContext<F>) -> Result<(), OpError> {
        let input = ctx.input(0);
        let matrix = matrix_of(&input)?;
        let gy = ctx.input(1);
        let gy = gy.iter().next().copied().ok_or_else(|| {
            OpError::IncompatibleShape("The gradient of a norm is a single number".into())
        })?;
        let mut gradient = Array2::<F>::zeros(matrix.dim());
        if !matrix.is_empty() {
            let (i, _) = largest_sum(&matrix, self.axis);
            let axis = Axis(self.axis);
            for (g, &x) in gradient
                .index_axis_mut(axis, i)
                .iter_mut()
                .zip(matrix.index_axis(axis, i))
            {
                *g = if x == F::zero() {
                    F::zero()
                } else {
                    gy * x.signum()
                };
            }
        }
        ctx.append_output(gradient.into_dyn());
        Ok(())
    }

    fn grad(&self, ctx: &mut GradientContext<F>) {
        // The signs are constant: only the gradient that came in is passed on.
        let x = *ctx.input(0);
        let gradient = *ctx.output_grad();
        let g = ctx.graph();
        let ones = crate::tensor_ops::ones(&crate::tensor_ops::shape(ctx.input(1)), g);
        let signs = Tensor::builder(g)
            .append_input(x, false)
            .append_input(ones, false)
            .build(LargestSumNormBackwardOp { axis: self.axis });
        let zeros = crate::tensor_ops::zeros(&crate::tensor_ops::shape(x), g);
        ctx.append_input_grad(0, Some(zeros));
        ctx.append_input_grad(1, Some(crate::tensor_ops::sum_all(gradient * signs)));
    }
}

// Public API functions

/// Compute the 1-norm of a matrix (maximum column sum)
#[allow(dead_code)]
pub fn norm1<'g, F: Float>(matrix: &Tensor<'g, F>) -> Tensor<'g, F> {
    Tensor::builder(matrix.graph())
        .append_input(matrix, false)
        .build(LargestSumNormOp { axis: 1 })
}

/// Compute the 2-norm of a matrix (largest singular value)
///
/// The same as [`spectral_norm`](crate::tensor_ops::spectral_norm).
#[allow(dead_code)]
pub fn norm2<'g, F: Float + scirs2_core::ndarray::ScalarOperand>(
    matrix: &Tensor<'g, F>,
) -> Tensor<'g, F> {
    crate::tensor_ops::norm_ops::spectral_norm(matrix)
}

/// Compute the infinity-norm of a matrix (maximum row sum)
#[allow(dead_code)]
pub fn norminf<'g, F: Float>(matrix: &Tensor<'g, F>) -> Tensor<'g, F> {
    Tensor::builder(matrix.graph())
        .append_input(matrix, false)
        .build(LargestSumNormOp { axis: 0 })
}

/// Compute the Frobenius norm of a matrix
/// This is an alias for the Frobenius norm in norm_ops.rs
#[allow(dead_code)]
pub fn normfro<'g, F: Float>(matrix: &Tensor<'g, F>) -> Tensor<'g, F> {
    crate::tensor_ops::norm_ops::frobenius_norm(matrix)
}
