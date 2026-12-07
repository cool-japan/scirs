//! GELU activation function implementation

use crate::activations::Activation;
use crate::error::Result;
use crate::layers::Layer;
use scirs2_core::ndarray::{Array, IxDyn, ScalarOperand, Zip};
use scirs2_core::numeric::erf::{norm_cdf_generic, norm_pdf_generic};
use scirs2_core::numeric::{Float, NumAssign};
use std::fmt::Debug;

/// Gaussian Error Linear Unit (GELU) activation function.
///
/// GELU activation is defined as f(x) = x * Phi(x) = 0.5 * x * (1 + erf(x / sqrt(2))).
/// [`GELU::new`] evaluates it exactly (through `scirs2_core::numeric::erf`);
/// [`GELU::fast`] uses the tanh approximation
/// f(x) = 0.5 * x * (1 + tanh(sqrt(2/π) * (x + 0.044715 * x^3))).
/// It was introduced in the paper "Gaussian Error Linear Units (GELUs)"
/// by Hendrycks and Gimpel, and is commonly used in transformer models like BERT and GPT.
///
/// # Examples
/// ```
/// use scirs2_neural::activations::GELU;
/// use scirs2_neural::activations::Activation;
/// use scirs2_core::ndarray::Array;
///
/// let gelu = GELU::new();
/// let input = Array::from_vec(vec![1.0, -1.0, 2.0, -2.0]).into_dyn();
/// let output = gelu.forward(&input).expect("Operation failed");
/// ```
#[derive(Debug, Clone, Copy)]
pub struct GELU {
    /// Whether to use fast approximation or exact formula
    fast: bool,
}

impl GELU {
    /// Create a new GELU activation function using the exact formula.
    pub fn new() -> Self {
        Self { fast: false }
    }

    /// Create a new GELU activation function using a fast approximation.
    /// This approximation is faster but slightly less accurate.
    pub fn fast() -> Self {
        Self { fast: true }
    }
}

impl Default for GELU {
    fn default() -> Self {
        Self::new()
    }
}

impl<F: Float + Debug + NumAssign> Activation<F> for GELU {
    fn forward(
        &self,
        input: &Array<F, scirs2_core::ndarray::IxDyn>,
    ) -> Result<Array<F, scirs2_core::ndarray::IxDyn>> {
        let mut output = input.clone();

        if self.fast {
            // Fast approximation: 0.5 * x * (1 + tanh(sqrt(2/π) * (x + 0.044715 * x^3)))
            let sqrt_2_over_pi =
                F::from(0.7978845608028654).expect("Failed to convert constant to float"); // sqrt(2/π)
            let coeff = F::from(0.044715).expect("Failed to convert constant to float");
            let half = F::from(0.5).expect("Failed to convert constant to float");
            let one = F::one();

            Zip::from(&mut output).for_each(|x| {
                let x3 = *x * *x * *x;
                let inner = sqrt_2_over_pi * (*x + coeff * x3);
                *x = half * *x * (one + inner.tanh());
            });
        } else {
            // Exact GELU: x * Phi(x) = 0.5 * x * (1 + erf(x / sqrt(2))), with Phi from the
            // exact kernels of `scirs2_core::numeric::erf` (evaluated in f64).
            Zip::from(&mut output).for_each(|x| {
                *x = *x * norm_cdf_generic(*x);
            });
        }

        Ok(output)
    }

    fn backward(
        &self,
        grad_output: &Array<F, scirs2_core::ndarray::IxDyn>,
        input: &Array<F, scirs2_core::ndarray::IxDyn>,
    ) -> Result<Array<F, scirs2_core::ndarray::IxDyn>> {
        let mut grad_input = Array::zeros(grad_output.raw_dim());

        if self.fast {
            let sqrt_2_over_pi =
                F::from(0.7978845608028654).expect("Failed to convert constant to float"); // sqrt(2/π)
            let coeff = F::from(0.044715).expect("Failed to convert constant to float");
            let half = F::from(0.5).expect("Failed to convert constant to float");
            let one = F::one();
            let three = F::from(3.0).expect("Failed to convert constant to float");

            Zip::from(&mut grad_input)
                .and(grad_output)
                .and(input)
                .for_each(|grad_in, &grad_out, &x| {
                    let x2 = x * x;
                    let x3 = x2 * x;
                    let inner = sqrt_2_over_pi * (x + coeff * x3);
                    let tanh_inner = inner.tanh();
                    let sech_sq = one - tanh_inner * tanh_inner;
                    let d_inner_dx = sqrt_2_over_pi * (one + three * coeff * x2);
                    let dgelu_dx = half * (one + tanh_inner) + half * x * sech_sq * d_inner_dx;
                    *grad_in = grad_out * dgelu_dx;
                });
        } else {
            // d/dx [x Phi(x)] = Phi(x) + x phi(x)
            Zip::from(&mut grad_input)
                .and(grad_output)
                .and(input)
                .for_each(|grad_in, &grad_out, &x| {
                    let dgelu_dx = norm_cdf_generic(x) + x * norm_pdf_generic(x);
                    *grad_in = grad_out * dgelu_dx;
                });
        }

        Ok(grad_input)
    }
}

impl<F: Float + Debug + ScalarOperand + NumAssign> Layer<F> for GELU {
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
        <Self as Activation<F>>::backward(self, grad_output, input)
    }

    fn update(&mut self, learningrate: F) -> Result<()> {
        Ok(())
    }
}

#[cfg(test)]
#[allow(clippy::excessive_precision)]
mod exact_gelu_tests {
    use super::*;
    use scirs2_core::ndarray::Array1;

    // Reference (mpmath 1.3.0, 40 digits):
    //   from mpmath import mp, mpf, ncdf, npdf; mp.dps = 40
    //   gelu(x) = x * ncdf(x);  d/dx gelu(x) = ncdf(x) + x * npdf(x)
    // The previous "exact" branch (a tanh form with a sqrt(pi/2) factor) gave
    // gelu(1) = 0.93206 and gelu(-1) = -0.06794 instead of 0.84134 / -0.15866.
    const XS: [f64; 8] = [-6.0, -3.0, -1.0, -0.1, 0.5, 1.0, 2.5, 5.0];
    const GELU: [f64; 8] = [
        -5.9195258702261888e-9,
        -0.0040496940948902836,
        -0.15865525393145705,
        -0.046017216272297104,
        0.34573123063700655,
        0.84134474606854295,
        2.4844758366855597,
        4.9999985667421406,
    ];
    const GRAD: [f64; 8] = [
        -3.5468709453902015e-8,
        -0.011945647204183927,
        -0.083315470587686298,
        0.42047690797526984,
        0.86749512465616284,
        1.0833154705876863,
        1.0376110859081452,
        1.0000071469460018,
    ];

    #[test]
    fn exact_gelu_forward_matches_reference() {
        let input = Array1::from_vec(XS.to_vec()).into_dyn();
        let out = Activation::<f64>::forward(&GELU::new(), &input).expect("forward");
        for (i, (&got, &want)) in out.iter().zip(GELU.iter()).enumerate() {
            assert!(
                (got - want).abs() <= 1e-14 * want.abs().max(1e-3),
                "x = {}: got {got:e}, want {want:e}",
                XS[i]
            );
        }
    }

    #[test]
    fn exact_gelu_backward_matches_reference() {
        let input = Array1::from_vec(XS.to_vec()).into_dyn();
        let ones = Array1::from_vec(vec![1.0; XS.len()]).into_dyn();
        let out = Activation::<f64>::backward(&GELU::new(), &ones, &input).expect("backward");
        for (i, (&got, &want)) in out.iter().zip(GRAD.iter()).enumerate() {
            assert!(
                (got - want).abs() <= 1e-14 * want.abs().max(1e-3),
                "x = {}: got {got:e}, want {want:e}",
                XS[i]
            );
        }
    }
}
