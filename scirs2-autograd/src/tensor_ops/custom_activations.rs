//! Custom activation functions
//!
//! `swish`, `mish`, `gelu` and `parametric_relu` are built in; [`register_activation`] adds others,
//! which [`custom_activation`] then finds by their name.

use crate::op::{ComputeContext, GradientContext, Op, OpError};
use crate::tensor::Tensor;
use crate::tensor_ops::matrix_calculus::append_unsupported_grad;
use crate::Float;
use std::any::Any;
use std::collections::BTreeMap;
use std::sync::{Arc, Mutex, MutexGuard, PoisonError};

/// Names of the functions that need no registration
const BUILT_IN: [&str; 4] = ["gelu", "mish", "parametric_relu", "swish"];

/// The registered functions by name. Each entry is an `Arc<dyn CustomActivation<F>>`, one for each
/// number type `F`.
type Registry = BTreeMap<String, Vec<Box<dyn Any + Send + Sync>>>;

static ACTIVATION_REGISTRY: Mutex<Registry> = Mutex::new(BTreeMap::new());

fn registry() -> MutexGuard<'static, Registry> {
    ACTIVATION_REGISTRY
        .lock()
        .unwrap_or_else(PoisonError::into_inner)
}

/// The function `name` for the number type `F`
fn find_activation<F: Float>(name: &str) -> Option<Arc<dyn CustomActivation<F>>> {
    registry()
        .get(name)?
        .iter()
        .find_map(|entry| entry.downcast_ref::<Arc<dyn CustomActivation<F>>>())
        .cloned()
}

/// Properties of activation functions for optimization hints
#[derive(Debug, Clone, Default)]
pub struct ActivationProperties {
    pub monotonic: bool,
    pub bounded: bool,
    pub lower_bound: Option<f64>,
    pub upper_bound: Option<f64>,
    pub smooth: bool,
    pub zero_crossing: bool,
}

/// Trait for defining custom activation functions
pub trait CustomActivation<F: Float>: Send + Sync {
    fn name(&self) -> &'static str;
    fn forward(&self, x: F) -> F;
    fn derivative(&self, x: F) -> F;
    fn properties(&self) -> ActivationProperties {
        ActivationProperties::default()
    }
}

/// Value and derivative of a built-in function
fn built_in<F: Float>(name: &str, params: &[f64], x: F) -> Option<(F, F)> {
    let (x, one) = (x.to_f64()?, 1.0_f64);
    let sigmoid = one / (one + (-x).exp());
    let (value, derivative) = match name {
        "swish" => (x * sigmoid, sigmoid + x * sigmoid * (one - sigmoid)),
        "mish" => {
            // ln(1 + eˣ) without overflow
            let t = (x.max(0.0) + (-x.abs()).exp().ln_1p()).tanh();
            (x * t, t + x * sigmoid * (one - t * t))
        }
        "gelu" => {
            use special::Error;
            // The distribution function of the normal distribution
            let phi = 0.5 * (-x * std::f64::consts::FRAC_1_SQRT_2).compl_error();
            let density = (-0.5 * x * x).exp() / (2.0 * std::f64::consts::PI).sqrt();
            (x * phi, phi + x * density)
        }
        "parametric_relu" => {
            let slope = if x > 0.0 {
                one
            } else {
                params.first().copied().unwrap_or(0.01)
            };
            (slope * x, slope)
        }
        _ => return None,
    };
    Some((F::from(value)?, F::from(derivative)?))
}

/// Values of the function `name`, or of its derivative
fn apply<F: Float>(
    name: &str,
    params: &[f64],
    input: &scirs2_core::ndarray::ArrayViewD<F>,
    derivative: bool,
) -> Result<scirs2_core::ndarray::ArrayD<F>, OpError> {
    if let Some(function) = find_activation::<F>(name) {
        return Ok(input.mapv(|x| {
            if derivative {
                function.derivative(x)
            } else {
                function.forward(x)
            }
        }));
    }
    if !BUILT_IN.contains(&name) {
        return Err(OpError::Other(format!(
            "Unknown activation function for this number type: {name}"
        )));
    }
    Ok(input.mapv(|x| match built_in(name, params, x) {
        Some((value, slope)) => {
            if derivative {
                slope
            } else {
                value
            }
        }
        None => F::nan(),
    }))
}

/// Operation for applying custom activation functions
pub struct CustomActivationOp {
    pub function_name: String,
    /// The first one is the slope of `parametric_relu` for negative numbers
    pub learnable_params: Vec<f64>,
}

impl<F: Float> Op<F> for CustomActivationOp {
    fn name(&self) -> &'static str {
        "CustomActivation"
    }

    fn compute(&self, ctx: &mut ComputeContext<F>) -> Result<(), OpError> {
        let output = apply(
            &self.function_name,
            &self.learnable_params,
            &ctx.input(0),
            false,
        )?;
        ctx.append_output(output);
        Ok(())
    }

    fn grad(&self, ctx: &mut GradientContext<F>) {
        let slope = Tensor::builder(ctx.graph())
            .append_input(ctx.input(0), false)
            .build(CustomActivationSlopeOp {
                function_name: self.function_name.clone(),
                learnable_params: self.learnable_params.clone(),
            });
        let grad_input = *ctx.output_grad() * slope;
        ctx.append_input_grad(0, Some(grad_input));
    }
}

/// Derivative of a custom activation function
struct CustomActivationSlopeOp {
    function_name: String,
    learnable_params: Vec<f64>,
}

impl<F: Float> Op<F> for CustomActivationSlopeOp {
    fn name(&self) -> &'static str {
        "CustomActivationSlope"
    }

    fn compute(&self, ctx: &mut ComputeContext<F>) -> Result<(), OpError> {
        let output = apply(
            &self.function_name,
            &self.learnable_params,
            &ctx.input(0),
            true,
        )?;
        ctx.append_output(output);
        Ok(())
    }

    fn grad(&self, ctx: &mut GradientContext<F>) {
        append_unsupported_grad(
            ctx,
            format!(
                "activation function {}: the second derivative is not known",
                self.function_name
            ),
        );
    }
}

/// Builder for creating custom activation functions
pub struct CustomActivationBuilder<F: Float> {
    name: String,
    forward_fn: Box<dyn Fn(F) -> F + Send + Sync>,
    derivative_fn: Option<Box<dyn Fn(F) -> F + Send + Sync>>,
    properties: ActivationProperties,
}

impl<F: Float> CustomActivationBuilder<F> {
    pub fn new(name: &str) -> Self {
        Self {
            name: name.to_string(),
            forward_fn: Box::new(|x| x),
            derivative_fn: None,
            properties: ActivationProperties::default(),
        }
    }

    pub fn forward<FFunc>(mut self, f: FFunc) -> Self
    where
        FFunc: Fn(F) -> F + Send + Sync + 'static,
    {
        self.forward_fn = Box::new(f);
        self
    }

    pub fn derivative<DFunc>(mut self, f: DFunc) -> Self
    where
        DFunc: Fn(F) -> F + Send + Sync + 'static,
    {
        self.derivative_fn = Some(Box::new(f));
        self
    }

    pub fn properties(mut self, props: ActivationProperties) -> Self {
        self.properties = props;
        self
    }

    pub fn build(self) -> impl CustomActivation<F> {
        BuiltCustomActivation {
            name: self.name,
            forward_fn: self.forward_fn,
            derivative_fn: self.derivative_fn,
            properties: self.properties,
        }
    }
}

/// A custom activation function built using the builder pattern
struct BuiltCustomActivation<F: Float> {
    #[allow(dead_code)]
    name: String,
    forward_fn: Box<dyn Fn(F) -> F + Send + Sync>,
    derivative_fn: Option<Box<dyn Fn(F) -> F + Send + Sync>>,
    properties: ActivationProperties,
}

impl<F: Float> CustomActivation<F> for BuiltCustomActivation<F> {
    fn name(&self) -> &'static str {
        "custom_built"
    }

    fn forward(&self, x: F) -> F {
        (self.forward_fn)(x)
    }

    fn derivative(&self, x: F) -> F {
        if let Some(ref derivative_fn) = self.derivative_fn {
            (derivative_fn)(x)
        } else {
            // The cube root of the precision balances rounding and the error of the formula, and the
            // difference of the two places is the step that was really made.
            let h = F::epsilon().cbrt() * x.abs().max(F::one());
            let (above, below) = (x + h, x - h);
            ((self.forward_fn)(above) - (self.forward_fn)(below)) / (above - below)
        }
    }

    fn properties(&self) -> ActivationProperties {
        self.properties.clone()
    }
}

// Public API functions

/// Registers a function for [`custom_activation`] under `name`, for the number type `F`
///
/// A function that was registered before under the same name, or a built-in one, is replaced.
///
/// ```
/// use scirs2_autograd as ag;
/// use ag::tensor_ops as T;
///
/// let cube = T::create_custom_activation::<f64>()
///     .forward(|x| x * x * x)
///     .derivative(|x| 3.0 * x * x)
///     .build();
/// T::register_activation("cube", cube);
/// ag::run(|g| {
///     let x = T::scalar(2.0, g);
///     let y = T::custom_activation(&x, "cube");
///     let slope = T::grad(&[y], &[x])[0];
///     assert_eq!(y.eval(g).expect("value")[[]], 8.0);
///     assert_eq!(slope.eval(g).expect("slope")[[]], 12.0);
/// });
/// ```
#[allow(dead_code)]
pub fn register_activation<F: Float + 'static>(
    name: &str,
    activation: impl CustomActivation<F> + 'static,
) {
    let function: Arc<dyn CustomActivation<F>> = Arc::new(activation);
    let mut registry = registry();
    let entries = registry.entry(name.to_string()).or_default();
    entries.retain(|entry| !entry.is::<Arc<dyn CustomActivation<F>>>());
    entries.push(Box::new(function));
}

/// Apply a custom activation function to a tensor
#[allow(dead_code)]
pub fn custom_activation<'g, F: Float>(
    tensor: &Tensor<'g, F>,
    function_name: &str,
) -> Tensor<'g, F> {
    let g = tensor.graph();
    Tensor::builder(g)
        .append_input(tensor, false)
        .build(CustomActivationOp {
            function_name: function_name.to_string(),
            learnable_params: vec![],
        })
}

/// Apply a parameterized custom activation function
#[allow(dead_code)]
pub fn parameterized_activation<'g, F: Float>(
    tensor: &Tensor<'g, F>,
    function_name: &str,
    params: &[f64],
) -> Tensor<'g, F> {
    let g = tensor.graph();
    Tensor::builder(g)
        .append_input(tensor, false)
        .build(CustomActivationOp {
            function_name: function_name.to_string(),
            learnable_params: params.to_vec(),
        })
}

/// Create a custom activation using the builder pattern
#[allow(dead_code)]
pub fn create_custom_activation<F: Float>() -> CustomActivationBuilder<F> {
    CustomActivationBuilder::new("custom")
}

/// Get list of registered activation functions
#[allow(dead_code)]
pub fn list_activation_functions() -> Vec<String> {
    let mut functions: Vec<String> = registry().keys().cloned().collect();
    functions.extend(BUILT_IN.map(String::from));
    functions.sort();
    functions.dedup();
    functions
}

/// Check if an activation function is registered
#[allow(dead_code)]
pub fn is_activation_registered(name: &str) -> bool {
    BUILT_IN.contains(&name) || registry().contains_key(name)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_activation_registry() {
        assert!(is_activation_registered("swish"));
        assert!(is_activation_registered("mish"));
        assert!(is_activation_registered("gelu"));
        assert!(!is_activation_registered("nonexistent"));

        let functions = list_activation_functions();
        assert!(functions.contains(&"swish".to_string()));
    }

    #[test]
    fn test_custom_activation_builder() {
        let custom = CustomActivationBuilder::<f32>::new("test")
            .forward(|x| x * x)
            .derivative(|x| 2.0 * x)
            .build();

        let x = 3.0f32;
        assert!((custom.forward(x) - 9.0).abs() < 1e-6);
        assert!((custom.derivative(x) - 6.0).abs() < 1e-6);
    }
}
