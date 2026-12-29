//! 2D Convolutional layer implementation
//!
//! Provides a fully-functional Conv2D layer with forward propagation,
//! backward propagation, and parameter updates.

use super::common::{validate_conv_params, PaddingMode};
use crate::error::{NeuralError, Result};
use crate::layers::{replace_params, Layer, OwnLock, ParamLayer};
use crate::utils::initializers::{layer_rng, Initializer};
use scirs2_core::ndarray::{Array, Array2, Array4, ArrayView2, Ix4, IxDyn, ScalarOperand};
use scirs2_core::numeric::{Float, NumAssign};
use scirs2_core::random::Rng;
use std::fmt::Debug;
use std::marker::PhantomData;

/// 2D Convolutional layer for neural networks
///
/// Applies a 2D convolution over an input signal composed of several input planes.
///
/// # Input Shape
/// - 4D tensor: (batch_size, in_channels, height, width)
///
/// # Output Shape
/// - 4D tensor: (batch_size, out_channels, out_height, out_width)
///   where out_height and out_width depend on padding mode and stride
///
/// # Examples
///
/// ```
/// use scirs2_neural::layers::{Conv2D, Layer};
/// use scirs2_core::ndarray::Array4;
///
/// // Create a Conv2D layer: 3 input channels, 16 output channels, 3x3 kernel
/// let conv = Conv2D::<f64>::new(3, 16, (3, 3), (1, 1), Some("conv1")).expect("Operation failed");
///
/// // Forward pass with batch of 2 images, 3 channels, 32x32 pixels
/// let input = Array4::<f64>::zeros((2, 3, 32, 32)).into_dyn();
/// let output = conv.forward(&input).expect("Operation failed");
///
/// // Output shape: (2, 16, 30, 30) for 'valid' padding
/// assert_eq!(output.shape()[0], 2);   // batch size
/// assert_eq!(output.shape()[1], 16);  // out_channels
/// ```
#[derive(Debug, Clone)]
pub struct Conv2D<F: Float + Debug + Send + Sync + NumAssign> {
    /// Number of input channels
    in_channels: usize,
    /// Number of output channels (filters)
    out_channels: usize,
    /// Kernel size (height, width)
    kernel_size: (usize, usize),
    /// Stride (height, width)
    stride: (usize, usize),
    /// Padding mode
    padding_mode: PaddingMode,
    /// Weight tensor: (out_channels, in_channels, kernel_h, kernel_w)
    weights: OwnLock<Array<F, IxDyn>>,
    /// Bias tensor: (out_channels,) or None
    bias: Option<OwnLock<Array<F, IxDyn>>>,
    /// Whether to use bias
    use_bias: bool,
    /// Weight gradients
    weight_grad: OwnLock<Array<F, IxDyn>>,
    /// Bias gradients
    bias_grad: Option<OwnLock<Array<F, IxDyn>>>,
    /// Cached input for backward pass
    input_cache: OwnLock<Option<Array<F, IxDyn>>>,
    /// Layer name
    name: Option<String>,
    /// Phantom data for type parameter
    _phantom: PhantomData<F>,
}

impl<F: Float + Debug + Send + Sync + ScalarOperand + NumAssign + 'static> Conv2D<F> {
    /// Create a new Conv2D layer with Xavier/Glorot initialization (normal distribution)
    ///
    /// The weights are the same in each run: their seed follows from the dimensions and
    /// the name. [`Conv2D::new_with_rng`] takes them from a generator instead; use it
    /// (or different names) for parallel branches with the same dimensions.
    ///
    /// # Arguments
    /// * `in_channels` - Number of input channels
    /// * `out_channels` - Number of output channels (filters)
    /// * `kernel_size` - Kernel size as (height, width)
    /// * `stride` - Stride as (height, width)
    /// * `name` - Optional name for the layer
    ///
    /// # Returns
    /// * A new Conv2D layer with initialized weights
    pub fn new(
        in_channels: usize,
        out_channels: usize,
        kernel_size: (usize, usize),
        stride: (usize, usize),
        name: Option<&str>,
    ) -> Result<Self> {
        let dimensions = [in_channels, out_channels, kernel_size.0, kernel_size.1];
        let mut rng = layer_rng(&dimensions, name.unwrap_or("Conv2D"));
        Self::new_with_rng(
            in_channels,
            out_channels,
            kernel_size,
            stride,
            name,
            &mut rng,
        )
    }

    /// Create a new Conv2D layer whose initial weights come from the given generator
    pub fn new_with_rng<R: Rng>(
        in_channels: usize,
        out_channels: usize,
        kernel_size: (usize, usize),
        stride: (usize, usize),
        name: Option<&str>,
        rng: &mut R,
    ) -> Result<Self> {
        validate_conv_params(in_channels, out_channels, kernel_size, stride)
            .map_err(NeuralError::InvalidArchitecture)?;

        let weights_shape = vec![out_channels, in_channels, kernel_size.0, kernel_size.1];

        // Xavier/Glorot initialization for convolutions
        // Standard deviation sqrt(2 / (fan_in + fan_out)) where fan_in = in_channels * kH * kW
        let fan_in = in_channels * kernel_size.0 * kernel_size.1;
        let fan_out = out_channels * kernel_size.0 * kernel_size.1;

        let weights =
            Initializer::XavierNormal.initialize(IxDyn(&weights_shape), fan_in, fan_out, rng)?;

        let weight_grad = Array::zeros(IxDyn(&weights_shape));
        let bias = Some(Array::zeros(IxDyn(&[out_channels])));
        let bias_grad = Some(Array::zeros(IxDyn(&[out_channels])));

        Ok(Self {
            in_channels,
            out_channels,
            kernel_size,
            stride,
            padding_mode: PaddingMode::Valid,
            weights: OwnLock::new(weights),
            bias: bias.map(OwnLock::new),
            use_bias: true,
            weight_grad: OwnLock::new(weight_grad),
            bias_grad: bias_grad.map(OwnLock::new),
            input_cache: OwnLock::new(None),
            name: name.map(String::from),
            _phantom: PhantomData,
        })
    }

    /// Create a Conv2D layer with custom padding mode
    pub fn with_padding(mut self, padding_mode: PaddingMode) -> Self {
        self.padding_mode = padding_mode;
        self
    }

    /// Create a Conv2D layer without bias
    pub fn without_bias(mut self) -> Self {
        self.use_bias = false;
        self.bias = None;
        self.bias_grad = None;
        self
    }

    /// Calculate the total number of parameters in this Conv2D layer
    ///
    /// Returns the sum of weight parameters and bias parameters.
    /// Weight parameters: out_channels * in_channels * kernel_h * kernel_w
    /// Bias parameters: out_channels (if use_bias is true, 0 otherwise)
    pub fn num_parameters(&self) -> usize {
        let weight_params =
            self.out_channels * self.in_channels * self.kernel_size.0 * self.kernel_size.1;
        let bias_params = if self.use_bias { self.out_channels } else { 0 };
        weight_params + bias_params
    }

    /// Output size and leading padding of one axis
    ///
    /// `Same` gives `ceil(input / stride)` outputs. An odd total padding has its larger half at the
    /// end, as in TensorFlow. A kernel that does not fit into the padded input gives one output.
    fn axis_geometry(&self, input: usize, kernel: usize, stride: usize) -> (usize, usize) {
        match self.padding_mode {
            PaddingMode::Valid => (input.saturating_sub(kernel) / stride + 1, 0),
            PaddingMode::Same => {
                let output = input.div_ceil(stride);
                let needed = (output.saturating_sub(1) * stride + kernel).saturating_sub(input);
                (output, needed / 2)
            }
            PaddingMode::Custom(pad) => {
                ((input + 2 * pad).saturating_sub(kernel) / stride + 1, pad)
            }
        }
    }

    /// Calls `visit(row, column, image, channel, height, width)` for every element of the input
    /// under every position of the kernel. `row` counts the elements of the kernel, `column` the
    /// positions; positions beyond the border are left out.
    fn for_each_patch_element(
        &self,
        shape: (usize, usize, usize, usize),
        mut visit: impl FnMut(usize, usize, [usize; 4]),
    ) {
        let (batch, channels, height, width) = shape;
        let ((kh, kw), (sh, sw)) = (self.kernel_size, self.stride);
        let (out_h, top) = self.axis_geometry(height, kh, sh);
        let (out_w, left) = self.axis_geometry(width, kw, sw);
        // Elements of the kernel that are inside of the input
        let inside = |start: usize, pad: usize, kernel: usize, size: usize| {
            pad.saturating_sub(start)..kernel.min((size + pad).saturating_sub(start))
        };
        for b in 0..batch {
            for oh in 0..out_h {
                for ow in 0..out_w {
                    let column = (b * out_h + oh) * out_w + ow;
                    for c in 0..channels {
                        for i in inside(oh * sh, top, kh, height) {
                            for j in inside(ow * sw, left, kw, width) {
                                let row = (c * kh + i) * kw + j;
                                let position = [b, c, oh * sh + i - top, ow * sw + j - left];
                                visit(row, column, position);
                            }
                        }
                    }
                }
            }
        }
    }

    /// Checks the input and copies the part of it under every position of the kernel into a column
    fn patches(&self, input: &Array<F, IxDyn>) -> Result<Array2<F>> {
        let view = input.view().into_dimensionality::<Ix4>().map_err(|_| {
            NeuralError::InvalidArchitecture(format!(
                "Conv2D expects 4D input (batch, channels, height, width), got {}D",
                input.ndim()
            ))
        })?;
        let (batch, channels, height, width) = view.dim();
        if channels != self.in_channels {
            return Err(NeuralError::InvalidArchitecture(format!(
                "Expected {} input channels, got {channels}",
                self.in_channels
            )));
        }
        let ((kh, kw), (sh, sw)) = (self.kernel_size, self.stride);
        let positions =
            batch * self.axis_geometry(height, kh, sh).0 * self.axis_geometry(width, kw, sw).0;
        let mut patches = Array2::<F>::zeros((channels * kh * kw, positions));
        self.for_each_patch_element(view.dim(), |row, column, position| {
            patches[[row, column]] = view[position];
        });
        Ok(patches)
    }

    /// The weights as a matrix with one row for each output channel
    fn weight_matrix(&self) -> Result<Array2<F>> {
        let weights = self.weights.read().map_err(|_| {
            NeuralError::InferenceError("Failed to acquire read lock on weights".to_string())
        })?;
        Array2::from_shape_vec(
            (self.out_channels, weights.len() / self.out_channels),
            weights.iter().copied().collect(),
        )
        .map_err(|e| NeuralError::ComputationError(format!("Failed to reshape weights: {e}")))
    }

    fn matmul(a: &ArrayView2<F>, b: &ArrayView2<F>) -> Result<Array2<F>> {
        scirs2_linalg::blas_accelerated::matmul(a, b)
            .map_err(|e| NeuralError::ComputationError(format!("BLAS matmul failed: {e}")))
    }

    /// 2D convolution as one matrix product: weights times patches (im2col)
    fn conv2d_forward(&self, input: &Array<F, IxDyn>) -> Result<Array<F, IxDyn>> {
        let patches = self.patches(input)?;
        let mut output = Self::matmul(&self.weight_matrix()?.view(), &patches.view())?;
        if let (true, Some(bias)) = (self.use_bias, &self.bias) {
            let bias = bias.read().map_err(|_| {
                NeuralError::InferenceError("Failed to acquire read lock on bias".to_string())
            })?;
            for (mut row, &b) in output.rows_mut().into_iter().zip(bias.iter()) {
                row.mapv_inplace(|v| v + b);
            }
        }
        let batch = input.shape()[0];
        let out_h = self
            .axis_geometry(input.shape()[2], self.kernel_size.0, self.stride.0)
            .0;
        let out_w = self
            .axis_geometry(input.shape()[3], self.kernel_size.1, self.stride.1)
            .0;
        Ok(
            Array::from_shape_fn((batch, self.out_channels, out_h, out_w), |(b, c, h, w)| {
                output[[c, (b * out_h + h) * out_w + w]]
            })
            .into_dyn(),
        )
    }

    /// Gradients with respect to the input, the weights and the bias
    #[allow(clippy::type_complexity)]
    fn conv2d_backward(
        &self,
        grad_output: &Array<F, IxDyn>,
    ) -> Result<(Array<F, IxDyn>, Array<F, IxDyn>, Option<Array<F, IxDyn>>)> {
        let cache = self.input_cache.read().map_err(|_| {
            NeuralError::InferenceError("Failed to acquire read lock on input cache".to_string())
        })?;
        let input = cache.as_ref().ok_or_else(|| {
            NeuralError::InferenceError(
                "No cached input for backward pass. Call forward() first.".to_string(),
            )
        })?;
        let patches = self.patches(input)?;
        let shape = input.shape();
        let ((kh, kw), (sh, sw)) = (self.kernel_size, self.stride);
        let (out_h, _) = self.axis_geometry(shape[2], kh, sh);
        let (out_w, _) = self.axis_geometry(shape[3], kw, sw);
        let expected = [shape[0], self.out_channels, out_h, out_w];
        if grad_output.shape() != expected {
            return Err(NeuralError::DimensionMismatch(format!(
                "Conv2D expects a gradient of the shape {expected:?}, got {:?}",
                grad_output.shape()
            )));
        }

        // One row for each output channel, one column for each position
        let grad = Array2::from_shape_fn((self.out_channels, patches.ncols()), |(c, k)| {
            grad_output[[k / (out_h * out_w), c, k / out_w % out_h, k % out_w]]
        });
        // The product can be stored by columns, so it cannot be reshaped in place.
        let grad_weights = Self::matmul(&grad.view(), &patches.t())?
            .to_shape(IxDyn(&[self.out_channels, self.in_channels, kh, kw]))
            .map_err(|e| NeuralError::ComputationError(format!("Failed to reshape gradient: {e}")))?
            .into_owned();
        let by_patches = Self::matmul(&self.weight_matrix()?.t(), &grad.view())?;
        let mut grad_input = Array4::<F>::zeros((shape[0], shape[1], shape[2], shape[3]));
        self.for_each_patch_element(grad_input.dim(), |row, column, position| {
            grad_input[position] += by_patches[[row, column]];
        });
        let grad_bias = self
            .use_bias
            .then(|| Array::from_shape_fn(IxDyn(&[self.out_channels]), |c| grad.row(c[0]).sum()));

        Ok((grad_input.into_dyn(), grad_weights, grad_bias))
    }
}

impl<F: Float + Debug + Send + Sync + ScalarOperand + NumAssign + 'static> Layer<F> for Conv2D<F> {
    fn forward(&self, input: &Array<F, IxDyn>) -> Result<Array<F, IxDyn>> {
        // Cache input for backward pass
        if let Ok(mut cache) = self.input_cache.write() {
            *cache = Some(input.clone());
        }

        self.conv2d_forward(input)
    }

    fn backward(
        &self,
        _input: &Array<F, IxDyn>,
        grad_output: &Array<F, IxDyn>,
    ) -> Result<Array<F, IxDyn>> {
        let (grad_input, grad_weights, grad_bias) = self.conv2d_backward(grad_output)?;

        // Store gradients
        if let Ok(mut wg) = self.weight_grad.write() {
            *wg = grad_weights;
        }

        if let (Some(ref bg_lock), Some(gb)) = (&self.bias_grad, grad_bias) {
            if let Ok(mut bg) = bg_lock.write() {
                *bg = gb;
            }
        }

        Ok(grad_input)
    }

    fn update(&mut self, learning_rate: F) -> Result<()> {
        // Update weights
        {
            let grad = self.weight_grad.read().map_err(|_| {
                NeuralError::InferenceError(
                    "Failed to acquire read lock on weight_grad".to_string(),
                )
            })?;

            let mut weights = self.weights.write().map_err(|_| {
                NeuralError::InferenceError("Failed to acquire write lock on weights".to_string())
            })?;

            for (w, g) in weights.iter_mut().zip(grad.iter()) {
                *w -= learning_rate * *g;
            }
        }

        // Update bias
        if let (Some(ref bias_lock), Some(ref bg_lock)) = (&self.bias, &self.bias_grad) {
            let grad = bg_lock.read().map_err(|_| {
                NeuralError::InferenceError("Failed to acquire read lock on bias_grad".to_string())
            })?;

            let mut bias = bias_lock.write().map_err(|_| {
                NeuralError::InferenceError("Failed to acquire write lock on bias".to_string())
            })?;

            for (b, g) in bias.iter_mut().zip(grad.iter()) {
                *b -= learning_rate * *g;
            }
        }

        Ok(())
    }

    fn layer_type(&self) -> &str {
        "Conv2D"
    }

    fn inputshape(&self) -> Option<Vec<usize>> {
        None // Dynamic input shape
    }

    fn outputshape(&self) -> Option<Vec<usize>> {
        None // Dynamic output shape based on input
    }

    fn name(&self) -> Option<&str> {
        self.name.as_deref()
    }

    fn as_any(&self) -> &dyn std::any::Any {
        self
    }

    fn as_any_mut(&mut self) -> &mut dyn std::any::Any {
        self
    }

    fn parameter_count(&self) -> usize {
        let weights_count =
            self.out_channels * self.in_channels * self.kernel_size.0 * self.kernel_size.1;
        let bias_count = if self.use_bias { self.out_channels } else { 0 };
        weights_count + bias_count
    }

    fn layer_description(&self) -> String {
        format!(
            "type:Conv2D, in_channels:{}, out_channels:{}, kernel:{}x{}, stride:{}x{}, params:{}",
            self.in_channels,
            self.out_channels,
            self.kernel_size.0,
            self.kernel_size.1,
            self.stride.0,
            self.stride.1,
            self.parameter_count()
        )
    }

    fn gradients(&self) -> Vec<Array<F, IxDyn>> {
        ParamLayer::get_gradients(self)
    }

    fn params(&self) -> Vec<Array<F, IxDyn>> {
        let mut params = Vec::new();
        if let Ok(w) = self.weights.read() {
            params.push(w.clone());
        }
        if let Some(ref bias_lock) = self.bias {
            if let Ok(b) = bias_lock.read() {
                params.push(b.clone());
            }
        }
        params
    }

    fn set_params(&mut self, params: &[Array<F, IxDyn>]) -> Result<()> {
        let lock = || NeuralError::InferenceError("Failed to acquire write lock".to_string());
        let mut weights = self.weights.write().map_err(|_| lock())?;
        let mut own = vec![&mut *weights];
        let mut bias = match &self.bias {
            Some(bias) => Some(bias.write().map_err(|_| lock())?),
            None => None,
        };
        own.extend(bias.as_deref_mut());
        replace_params(&mut own, params)
    }
}

impl<F: Float + Debug + Send + Sync + ScalarOperand + NumAssign + 'static> ParamLayer<F>
    for Conv2D<F>
{
    fn get_parameters(&self) -> Vec<Array<F, IxDyn>> {
        let mut params = Vec::new();

        if let Ok(w) = self.weights.read() {
            params.push(w.clone());
        }

        if let Some(ref bias_lock) = self.bias {
            if let Ok(b) = bias_lock.read() {
                params.push(b.clone());
            }
        }

        params
    }

    fn set_parameters(&mut self, params: Vec<Array<F, IxDyn>>) -> Result<()> {
        let expected = if self.use_bias { 2 } else { 1 };
        if params.len() != expected {
            return Err(NeuralError::InvalidArchitecture(format!(
                "Expected {expected} parameters, got {}",
                params.len()
            )));
        }
        Layer::set_params(self, &params)
    }

    fn get_gradients(&self) -> Vec<Array<F, IxDyn>> {
        let mut grads = Vec::new();

        if let Ok(wg) = self.weight_grad.read() {
            grads.push(wg.clone());
        }

        if let Some(ref bg_lock) = self.bias_grad {
            if let Ok(bg) = bg_lock.read() {
                grads.push(bg.clone());
            }
        }

        grads
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use scirs2_core::ndarray::Array4;

    #[test]
    fn test_conv2d_creation() {
        let conv =
            Conv2D::<f64>::new(3, 16, (3, 3), (1, 1), Some("conv1")).expect("Operation failed");
        assert_eq!(conv.in_channels, 3);
        assert_eq!(conv.out_channels, 16);
        assert_eq!(conv.kernel_size, (3, 3));
        assert_eq!(conv.stride, (1, 1));
    }

    #[test]
    fn test_conv2d_forward_shape() {
        let conv =
            Conv2D::<f64>::new(3, 16, (3, 3), (1, 1), Some("conv1")).expect("Operation failed");

        // Input: (batch=2, channels=3, height=32, width=32)
        let input = Array4::<f64>::zeros((2, 3, 32, 32)).into_dyn();
        let output = conv.forward(&input).expect("Operation failed");

        // Output: (batch=2, channels=16, height=30, width=30) for valid padding
        assert_eq!(output.shape(), &[2, 16, 30, 30]);
    }

    #[test]
    fn test_conv2d_forward_with_stride() {
        let conv = Conv2D::<f64>::new(1, 8, (3, 3), (2, 2), Some("conv_stride"))
            .expect("Operation failed");

        // Input: (batch=1, channels=1, height=16, width=16)
        let input = Array4::<f64>::zeros((1, 1, 16, 16)).into_dyn();
        let output = conv.forward(&input).expect("Operation failed");

        // Output: (batch=1, channels=8, height=7, width=7)
        assert_eq!(output.shape(), &[1, 8, 7, 7]);
    }

    #[test]
    fn test_conv2d_backward() {
        let conv =
            Conv2D::<f64>::new(2, 4, (3, 3), (1, 1), Some("conv_back")).expect("Operation failed");

        let input = Array4::<f64>::from_elem((1, 2, 8, 8), 1.0).into_dyn();
        let _output = conv.forward(&input).expect("Operation failed");

        let grad_output = Array4::<f64>::from_elem((1, 4, 6, 6), 0.1).into_dyn();
        let grad_input = conv
            .backward(&input, &grad_output)
            .expect("Operation failed");

        assert_eq!(grad_input.shape(), &[1, 2, 8, 8]);
    }

    #[test]
    fn test_conv2d_parameter_count() {
        let conv = Conv2D::<f64>::new(3, 16, (3, 3), (1, 1), None).expect("Operation failed");

        // weights: 16 * 3 * 3 * 3 = 432
        // bias: 16
        // total: 448
        assert_eq!(conv.parameter_count(), 448);
    }

    #[test]
    fn test_conv2d_without_bias() {
        let conv = Conv2D::<f64>::new(3, 16, (3, 3), (1, 1), None)
            .expect("Operation failed")
            .without_bias();

        // weights only: 16 * 3 * 3 * 3 = 432
        assert_eq!(conv.parameter_count(), 432);
    }

    #[test]
    fn test_conv2d_same_padding() {
        let conv = Conv2D::<f64>::new(8, 16, (3, 3), (1, 1), None)
            .expect("Operation failed")
            .with_padding(PaddingMode::Same);

        let input = Array4::<f64>::from_elem((4, 8, 16, 16), 0.5).into_dyn();

        let output = conv.forward(&input).expect("Operation failed");
        // With Same padding and stride 1, output spatial dims = input spatial dims
        assert_eq!(output.shape(), &[4, 16, 16, 16]);
    }

    #[test]
    fn test_conv2d_custom_padding() {
        let conv = Conv2D::<f64>::new(8, 16, (3, 3), (1, 1), None)
            .expect("Operation failed")
            .with_padding(PaddingMode::Custom(2));

        let input = Array4::<f64>::from_elem((4, 8, 16, 16), 0.5).into_dyn();

        let output = conv.forward(&input).expect("Operation failed");
        // With padding=2, output = (16 + 2*2 - 3)/1 + 1 = 18
        assert_eq!(output.shape(), &[4, 16, 18, 18]);
    }
}
