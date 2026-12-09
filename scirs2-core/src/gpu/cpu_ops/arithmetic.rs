//! Activation function CPU fallback implementations.
//!
//! Provides forward and backward passes for ReLU, Sigmoid, Tanh, and GELU
//! used by the [`super::GpuContext`] CPU fallback operations.

use super::traits::{FloatOps, NumericOps};

// =============================================================================
// Activation functions (forward passes)
// =============================================================================

/// CPU fallback for ReLU: max(0, x)
pub(super) fn relu_cpu<T: FloatOps>(data: &[T]) -> Vec<T> {
    data.iter().map(|&x| x.max(T::zero())).collect()
}

/// CPU fallback for ReLU backward: grad * (input > 0 ? 1 : 0)
pub(super) fn relu_backward_cpu<T: FloatOps>(grad: &[T], input: &[T]) -> Vec<T> {
    grad.iter()
        .zip(input.iter())
        .map(|(&g, &x)| {
            if x.partial_lt(T::zero()) || x.to_f64() == 0.0 {
                T::zero()
            } else {
                g
            }
        })
        .collect()
}

/// CPU fallback for sigmoid: 1 / (1 + exp(-x))
pub(super) fn sigmoid_cpu<T: FloatOps>(data: &[T]) -> Vec<T> {
    data.iter()
        .map(|&x| {
            let exp_neg_x = x.neg().exp();
            T::one().div(T::one().add(exp_neg_x))
        })
        .collect()
}

/// CPU fallback for sigmoid backward: grad * sigmoid(x) * (1 - sigmoid(x))
pub(super) fn sigmoid_backward_cpu<T: FloatOps>(grad: &[T], input: &[T]) -> Vec<T> {
    grad.iter()
        .zip(input.iter())
        .map(|(&g, &x)| {
            let exp_neg_x = x.neg().exp();
            let sig = T::one().div(T::one().add(exp_neg_x));
            g.mul(sig.mul(T::one().sub(sig)))
        })
        .collect()
}

/// CPU fallback for tanh
pub(super) fn tanh_cpu<T: FloatOps>(data: &[T]) -> Vec<T> {
    data.iter().map(|&x| x.tanh_val()).collect()
}

/// CPU fallback for tanh backward: grad * (1 - tanh(x)^2)
pub(super) fn tanh_backward_cpu<T: FloatOps>(grad: &[T], input: &[T]) -> Vec<T> {
    grad.iter()
        .zip(input.iter())
        .map(|(&g, &x)| {
            let t = x.tanh_val();
            g.mul(T::one().sub(t.mul(t)))
        })
        .collect()
}

/// CPU fallback for GELU: x * Phi(x) = x * 0.5 * erfc(-x / sqrt(2))
pub(super) fn gelu_cpu<T: FloatOps>(data: &[T]) -> Vec<T> {
    data.iter().map(|&x| x.mul(x.norm_cdf())).collect()
}

/// CPU fallback for GELU backward:
/// d/dx[GELU(x)] = Phi(x) + x * phi(x), with Phi / phi the standard normal CDF / PDF
pub(super) fn gelu_backward_cpu<T: FloatOps>(grad: &[T], input: &[T]) -> Vec<T> {
    grad.iter()
        .zip(input.iter())
        .map(|(&g, &x)| {
            // d/dx GELU = cdf + x * pdf; gradient = grad * d/dx GELU
            g.mul(x.norm_cdf().add(x.mul(x.norm_pdf())))
        })
        .collect()
}
