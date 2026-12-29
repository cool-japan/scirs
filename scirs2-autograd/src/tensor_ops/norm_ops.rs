use crate::op::{ComputeContext, GradientContext, Op, OpError};
use crate::tensor::Tensor;
use crate::tensor_ops;
use crate::Float;
use scirs2_core::ndarray::{s, Array1, Array2, ArrayView2, Ix2, ScalarOperand};

use super::advanced_decompositions::{compute_svd_jacobi, SVDResult};
use super::matrix_calculus::append_unsupported_grad;

/// Frobenius norm operation with improved gradient computation
pub struct FrobeniusNormOp;

impl<F: Float> Op<F> for FrobeniusNormOp {
    fn name(&self) -> &'static str {
        "FrobeniusNorm"
    }

    fn compute(&self, ctx: &mut ComputeContext<F>) -> Result<(), OpError> {
        let input = ctx.input(0);
        let input_array = input.view();

        let mut sum_squared = F::zero();
        for &elem in input_array.iter() {
            sum_squared += elem * elem;
        }

        let norm = sum_squared.sqrt();
        ctx.append_output(scirs2_core::ndarray::arr0(norm).into_dyn());
        Ok(())
    }

    fn grad(&self, ctx: &mut GradientContext<F>) {
        // d ||x||_F / dx = x / ||x||_F, built entirely out of tensor operations so the
        // gradient is a real node in the graph.
        //
        // This op used to `.eval()` its input and the incoming cotangent *while the
        // backward graph was being constructed* and splice the numbers back in with
        // `convert_to_tensor`. That is a snapshot, not a gradient, and both of its
        // failure arms were silent:
        //
        //   * whenever either eval failed -- the operand is not evaluable yet at
        //     backward-construction time -- it reported *no* gradient at all, which the
        //     backward pass reads back as zero. Measured on the old code: a fed
        //     placeholder and a `VariableEnvironment` variable both came back 0 instead
        //     of x / ||x||_F (see `norm_frobenius_gradient_flows_through_a_placeholder`
        //     and `norm_frobenius_gradient_tracks_the_current_variable_value` in
        //     tests/gradient_fd_harness.rs);
        //   * when the evals did succeed, the spliced `convert_to_tensor` constant froze
        //     the gradient at the value the input happened to have, and, being a
        //     constant, carried no derivative of its own -- so second-order
        //     differentiation through the Frobenius norm collapsed to zero.
        //
        // The output tensor (`||x||_F`, already a node) is reused as the denominator
        // instead of recomputing the sum of squares.
        let grad_output = ctx.output_grad();
        let input = ctx.input(0);
        let output = ctx.output();
        let g = ctx.graph();

        // The Frobenius norm is not differentiable at x = 0; flooring the denominator
        // makes that point report a zero gradient instead of NaN, and is otherwise inert.
        let floor = tensor_ops::scalar(F::min_positive_value(), g);
        let safe_norm = tensor_ops::maximum(output, floor);
        let grad_input = tensor_ops::mul(tensor_ops::div(input, safe_norm), grad_output);
        ctx.append_input_grad(0, Some(grad_input));
    }
}

/// Spectral norm operation with proper gradient computation
pub struct SpectralNormOp;

impl<F: Float + scirs2_core::ndarray::ScalarOperand> Op<F> for SpectralNormOp {
    fn name(&self) -> &'static str {
        "SpectralNorm"
    }

    fn compute(&self, ctx: &mut ComputeContext<F>) -> Result<(), OpError> {
        let input = ctx.input(0);
        let shape = input.shape();

        if shape.len() != 2 {
            return Err(OpError::IncompatibleShape(
                "Spectral norm requires 2D matrix".into(),
            ));
        }

        // Convert input to 2D matrix
        let matrix = input
            .view()
            .into_dimensionality::<Ix2>()
            .map_err(|_| OpError::IncompatibleShape("Failed to convert to 2D array".into()))?;

        let (_, sigma, _) = singular_values(&matrix)?;
        let largest = sigma.first().copied().unwrap_or_else(F::zero);
        ctx.append_output(scirs2_core::ndarray::arr0(largest).into_dyn());
        Ok(())
    }

    fn grad(&self, ctx: &mut GradientContext<F>) {
        append_singular_value_grad(ctx, false);
    }
}

/// Nuclear norm operation with proper gradient computation
pub struct NuclearNormOp;

impl<F: Float + scirs2_core::ndarray::ScalarOperand> Op<F> for NuclearNormOp {
    fn name(&self) -> &'static str {
        "NuclearNorm"
    }

    fn compute(&self, ctx: &mut ComputeContext<F>) -> Result<(), OpError> {
        let input = ctx.input(0);
        let shape = input.shape();

        if shape.len() != 2 {
            return Err(OpError::IncompatibleShape(
                "Nuclear norm requires 2D matrix".into(),
            ));
        }

        // Convert input to 2D matrix
        let matrix = input
            .view()
            .into_dimensionality::<Ix2>()
            .map_err(|_| OpError::IncompatibleShape("Failed to convert to 2D array".into()))?;

        let (_, sigma, _) = singular_values(&matrix)?;
        let sum = sigma.iter().fold(F::zero(), |sum, &x| sum + x);
        ctx.append_output(scirs2_core::ndarray::arr0(sum).into_dyn());
        Ok(())
    }

    fn grad(&self, ctx: &mut GradientContext<F>) {
        append_singular_value_grad(ctx, true);
    }
}

/// Singular value decomposition of a matrix in any unit
fn singular_values<F: Float + ScalarOperand>(matrix: &ArrayView2<F>) -> SVDResult<F> {
    if matrix.iter().any(|x| !x.is_finite()) {
        return Err(OpError::Other(
            "norm: the matrix has elements that are not finite".into(),
        ));
    }
    let largest = matrix.iter().fold(F::zero(), |m, x| m.max(x.abs()));
    let unit = if largest > F::zero() {
        largest
    } else {
        F::one()
    };
    let (u, sigma, vt) = compute_svd_jacobi(&matrix.mapv(|x| x / unit).view(), false)?;
    Ok((u, sigma * unit, vt))
}

fn append_singular_value_grad<F: Float + ScalarOperand>(ctx: &mut GradientContext<F>, sum: bool) {
    let gy = *ctx.output_grad();
    let input = *ctx.input(0);
    let gx = Tensor::builder(ctx.graph())
        .append_input(input, false)
        .append_input(gy, false)
        .build(SingularValueNormBackwardOp { sum });
    ctx.append_input_grad(0, Some(gx));
}

/// Gradient of the largest singular value, `u v^T`, or of the sum of all, `U V^T`
///
/// Where the norm has a corner, it is one of the subgradients: vanishing singular values do not
/// contribute to the sum.
struct SingularValueNormBackwardOp {
    sum: bool,
}

impl<F: Float + ScalarOperand> Op<F> for SingularValueNormBackwardOp {
    fn name(&self) -> &'static str {
        "SingularValueNormBackward"
    }

    fn compute(&self, ctx: &mut ComputeContext<F>) -> Result<(), OpError> {
        let input = ctx.input(0);
        let matrix = input
            .view()
            .into_dimensionality::<Ix2>()
            .map_err(|_| OpError::IncompatibleShape("Failed to convert to 2D array".into()))?;
        let gy = ctx.input(1).iter().fold(F::zero(), |sum, &x| sum + x);
        let (u, sigma, vt) = singular_values(&matrix)?;
        let largest = sigma.first().copied().unwrap_or_else(F::zero);
        let size = F::from(matrix.len()).unwrap_or_else(F::one);
        let rank = sigma
            .iter()
            .filter(|&&x| x > largest * size * F::epsilon())
            .count();
        let count = if self.sum { rank } else { rank.min(1) };
        let gradient = u
            .slice(s![.., ..count])
            .dot(&vt.slice(s![..count, ..]))
            .mapv(|x| x * gy);
        ctx.append_output(gradient.into_dyn());
        Ok(())
    }

    fn grad(&self, ctx: &mut GradientContext<F>) {
        append_unsupported_grad(
            ctx,
            "spectral and nuclear norm: no second derivatives".into(),
        );
    }
}

// Public API functions

#[allow(dead_code)]
pub fn frobenius_norm<'g, F: Float>(matrix: &Tensor<'g, F>) -> Tensor<'g, F> {
    let g = matrix.graph();
    Tensor::builder(g)
        .append_input(matrix, false)
        .build(FrobeniusNormOp)
}

#[allow(dead_code)]
pub fn spectral_norm<'g, F: Float + scirs2_core::ndarray::ScalarOperand>(
    matrix: &Tensor<'g, F>,
) -> Tensor<'g, F> {
    let g = matrix.graph();
    Tensor::builder(g)
        .append_input(matrix, false)
        .build(SpectralNormOp)
}

#[allow(dead_code)]
pub fn nuclear_norm<'g, F: Float + scirs2_core::ndarray::ScalarOperand>(
    matrix: &Tensor<'g, F>,
) -> Tensor<'g, F> {
    let g = matrix.graph();
    Tensor::builder(g)
        .append_input(matrix, false)
        .build(NuclearNormOp)
}
