//! Softmax activation function implementation

use crate::activations::Activation;
use crate::error::{NeuralError, Result};
use crate::layers::Layer;
use scirs2_core::ndarray::{Array, Axis, IxDyn, ScalarOperand};
use scirs2_core::numeric::{Float, NumAssign};
use std::fmt::Debug;

/// Softmax activation function.
///
/// Softmax applies the softmax function along a specified axis.
/// It's commonly used as the final activation in classification networks.
///
/// # Examples
/// ```
/// use scirs2_neural::activations::Softmax;
/// use scirs2_neural::activations::Activation;
/// use scirs2_core::ndarray::Array;
///
/// let softmax = Softmax::new(0);
/// let input = Array::from_vec(vec![1.0, 2.0, 3.0]).into_dyn();
/// let output = softmax.forward(&input).expect("Operation failed");
/// ```
#[derive(Debug, Clone, Copy)]
pub struct Softmax {
    /// The axis along which to apply softmax
    axis: usize,
}

impl Softmax {
    /// Create a new Softmax activation function.
    ///
    /// # Arguments
    /// * `axis` - The axis along which to apply softmax
    pub fn new(axis: usize) -> Self {
        Self { axis }
    }
}

impl Default for Softmax {
    fn default() -> Self {
        Self::new(0)
    }
}

/// Softmax along one axis: `exp(x) / sum(exp(x))` for each lane of the axis
pub(crate) fn softmax_along<F: Float>(
    input: &Array<F, IxDyn>,
    axis: usize,
) -> Result<Array<F, IxDyn>> {
    if axis >= input.ndim() {
        return Err(NeuralError::InferenceError(format!(
            "Softmax axis {axis} is out of bounds for input with {} dimensions",
            input.ndim()
        )));
    }
    let mut output = input.clone();
    for mut lane in output.lanes_mut(Axis(axis)) {
        // Without the largest value exp would overflow
        let largest = lane.fold(F::neg_infinity(), |largest, &x| largest.max(x));
        lane.mapv_inplace(|x| (x - largest).exp());
        let sum = lane.fold(F::zero(), |sum, &x| sum + x);
        lane.mapv_inplace(|x| x / sum);
    }
    Ok(output)
}

/// Gradient of a loss with respect to the input of a softmax: `s (g - sum(g s))` for each lane of
/// the axis, with the output `s` of the softmax and the gradient `g` with respect to it
pub(crate) fn softmax_gradient<F: Float>(
    grad_output: &Array<F, IxDyn>,
    output: &Array<F, IxDyn>,
    axis: usize,
) -> Result<Array<F, IxDyn>> {
    if axis >= output.ndim() || grad_output.shape() != output.shape() {
        return Err(NeuralError::InferenceError(format!(
            "Softmax along axis {axis}: gradient of the shape {:?} for an output of the shape {:?}",
            grad_output.shape(),
            output.shape()
        )));
    }
    let mut gradient = output.clone();
    for (mut lane, given) in gradient
        .lanes_mut(Axis(axis))
        .into_iter()
        .zip(grad_output.lanes(Axis(axis)))
    {
        let mean = lane
            .iter()
            .zip(given)
            .fold(F::zero(), |sum, (&s, &g)| sum + s * g);
        lane.zip_mut_with(&given, |s, &g| *s = *s * (g - mean));
    }
    Ok(gradient)
}

impl<F: Float + Debug + NumAssign> Activation<F> for Softmax {
    fn forward(
        &self,
        input: &Array<F, scirs2_core::ndarray::IxDyn>,
    ) -> Result<Array<F, scirs2_core::ndarray::IxDyn>> {
        softmax_along(input, self.axis)
    }

    fn backward(
        &self,
        grad_output: &Array<F, scirs2_core::ndarray::IxDyn>,
        output: &Array<F, scirs2_core::ndarray::IxDyn>,
    ) -> Result<Array<F, scirs2_core::ndarray::IxDyn>> {
        softmax_gradient(grad_output, output, self.axis)
    }
}

impl<F: Float + Debug + ScalarOperand + NumAssign> Layer<F> for Softmax {
    fn as_any(&self) -> &dyn std::any::Any {
        self
    }

    fn as_any_mut(&mut self) -> &mut dyn std::any::Any {
        self
    }

    fn forward(&self, input: &Array<F, IxDyn>) -> Result<Array<F, IxDyn>> {
        <Self as Activation<F>>::forward(self, input)
    }

    fn backward(
        &self,
        input: &Array<F, IxDyn>,
        grad_output: &Array<F, IxDyn>,
    ) -> Result<Array<F, IxDyn>> {
        // For softmax, we need the output, not the input for backward pass
        let _output = <Self as Activation<F>>::forward(self, input)?;
        <Self as Activation<F>>::backward(self, grad_output, &_output)
    }

    fn update(&mut self, learningrate: F) -> Result<()> {
        Ok(())
    }
}
