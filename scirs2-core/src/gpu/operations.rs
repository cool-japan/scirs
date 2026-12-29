//! The operations of [`GpuContext`]: products of matrices, activations, reductions.
//!
//! A context for the CPU computes them for all element types. A context for a GPU computes them
//! on the device or returns an error; it does not compute on the CPU instead. Implemented are:
//!
//! | Backend | Elements | Operations |
//! |---|---|---|
//! | WebGPU | `f32` | `gemm*`, `relu*`, `sigmoid*`, `tanh*`, `scale`, `sum`, `mean`, `max`, `min` (`*_all` and `*_axis`) |
//! | Metal, OpenCL | none | [`GpuError::BackendNotSupported`] |
//!
//! WebGPU has no `f64`: buffers of `f64` give [`GpuError::UnsupportedDataType`].

use super::{kernels, GpuBackend, GpuBuffer, GpuBufferImpl, GpuContext, GpuDataType, GpuError};
use std::sync::Arc;

impl GpuContext {
    /// Global sum reduction
    pub fn sum_all<T: GpuDataType>(&self, buffer: &GpuBuffer<T>) -> Result<GpuBuffer<T>, GpuError> {
        if self.backend == GpuBackend::Cpu {
            return self.sum_all_cpu_fallback(buffer);
        }
        let n = buffer.len();
        self.on_device(
            F32Operation::Reduce { n, kind: Fold::Sum },
            &[buffer],
            &[n],
            1,
        )
    }

    /// Global mean reduction
    pub fn mean_all<T: GpuDataType>(
        &self,
        buffer: &GpuBuffer<T>,
    ) -> Result<GpuBuffer<T>, GpuError> {
        if self.backend == GpuBackend::Cpu {
            return self.mean_all_cpu_fallback(buffer);
        }
        let sum = self.sum_all(buffer)?;
        let factor = 1.0 / buffer.len() as f32;
        self.on_device(F32Operation::Scale { n: 1, factor }, &[&sum], &[1], 1)
    }

    /// Global max reduction
    pub fn max_all<T: GpuDataType>(&self, buffer: &GpuBuffer<T>) -> Result<GpuBuffer<T>, GpuError> {
        if self.backend == GpuBackend::Cpu {
            return self.max_all_cpu_fallback(buffer);
        }
        let n = buffer.len();
        self.on_device(
            F32Operation::Reduce { n, kind: Fold::Max },
            &[buffer],
            &[n],
            1,
        )
    }

    /// Global min reduction
    pub fn min_all<T: GpuDataType>(&self, buffer: &GpuBuffer<T>) -> Result<GpuBuffer<T>, GpuError> {
        if self.backend == GpuBackend::Cpu {
            return self.min_all_cpu_fallback(buffer);
        }
        let n = buffer.len();
        self.on_device(
            F32Operation::Reduce { n, kind: Fold::Min },
            &[buffer],
            &[n],
            1,
        )
    }

    /// Sum reduction along an axis
    pub fn sum_axis<T: GpuDataType>(
        &self,
        buffer: &GpuBuffer<T>,
        shape: &[usize],
        axis: usize,
    ) -> Result<GpuBuffer<T>, GpuError> {
        if self.backend == GpuBackend::Cpu {
            return self.sum_axis_cpu_fallback(buffer, shape, axis);
        }
        self.reduce_axis(buffer, shape, axis, Fold::Sum)
    }

    /// Mean reduction along an axis
    pub fn mean_axis<T: GpuDataType>(
        &self,
        buffer: &GpuBuffer<T>,
        shape: &[usize],
        axis: usize,
    ) -> Result<GpuBuffer<T>, GpuError> {
        if self.backend == GpuBackend::Cpu {
            return self.mean_axis_cpu_fallback(buffer, shape, axis);
        }
        let sum = self.reduce_axis(buffer, shape, axis, Fold::Sum)?;
        let (n, factor) = (sum.len(), 1.0 / shape[axis] as f32);
        self.on_device(F32Operation::Scale { n, factor }, &[&sum], &[n], n)
    }

    /// Max reduction along an axis
    pub fn max_axis<T: GpuDataType>(
        &self,
        buffer: &GpuBuffer<T>,
        shape: &[usize],
        axis: usize,
    ) -> Result<GpuBuffer<T>, GpuError> {
        if self.backend == GpuBackend::Cpu {
            return self.max_axis_cpu_fallback(buffer, shape, axis);
        }
        self.reduce_axis(buffer, shape, axis, Fold::Max)
    }

    /// Min reduction along an axis
    pub fn min_axis<T: GpuDataType>(
        &self,
        buffer: &GpuBuffer<T>,
        shape: &[usize],
        axis: usize,
    ) -> Result<GpuBuffer<T>, GpuError> {
        if self.backend == GpuBackend::Cpu {
            return self.min_axis_cpu_fallback(buffer, shape, axis);
        }
        self.reduce_axis(buffer, shape, axis, Fold::Min)
    }

    /// Broadcast a buffer to a different shape
    pub fn broadcast<T: GpuDataType>(
        &self,
        buffer: &GpuBuffer<T>,
        from_shape: &[usize],
        to_shape: &[usize],
    ) -> Result<GpuBuffer<T>, GpuError> {
        if self.backend == GpuBackend::Cpu {
            return self.broadcast_cpu_fallback(buffer, from_shape, to_shape);
        }
        Err(GpuError::BackendNotSupported(self.backend))
    }

    /// Scale a buffer by a scalar value
    pub fn scale<T: GpuDataType>(
        &self,
        buffer: &GpuBuffer<T>,
        scalar: T,
    ) -> Result<GpuBuffer<T>, GpuError> {
        if self.backend == GpuBackend::Cpu {
            return self.scale_cpu_fallback(buffer, scalar);
        }
        let Some(factor) = (&scalar as &dyn std::any::Any).downcast_ref::<f32>() else {
            return Err(self.unsupported_type::<T>());
        };
        let n = buffer.len();
        self.on_device(
            F32Operation::Scale { n, factor: *factor },
            &[buffer],
            &[n],
            n,
        )
    }

    /// General matrix multiplication: C = A @ B
    pub fn gemm<T: GpuDataType>(
        &self,
        a: &GpuBuffer<T>,
        b: &GpuBuffer<T>,
        m: usize,
        k: usize,
        n: usize,
    ) -> Result<GpuBuffer<T>, GpuError> {
        if self.backend == GpuBackend::Cpu {
            return self.gemm_cpu_fallback(a, b, m, k, n);
        }
        let transpose = Transpose::None;
        self.on_device(
            F32Operation::Gemm { m, k, n, transpose },
            &[a, b],
            &[m * k, k * n],
            m * n,
        )
    }

    /// GEMM with transposed B: C = A @ B^T
    pub fn gemm_transpose_b<T: GpuDataType>(
        &self,
        a: &GpuBuffer<T>,
        b: &GpuBuffer<T>,
        m: usize,
        k: usize,
        n: usize,
    ) -> Result<GpuBuffer<T>, GpuError> {
        if self.backend == GpuBackend::Cpu {
            return self.gemm_transpose_b_cpu_fallback(a, b, m, k, n);
        }
        let transpose = Transpose::B;
        self.on_device(
            F32Operation::Gemm { m, k, n, transpose },
            &[a, b],
            &[m * k, k * n],
            m * n,
        )
    }

    /// GEMM with transposed A: C = A^T @ B
    pub fn gemm_transpose_a<T: GpuDataType>(
        &self,
        a: &GpuBuffer<T>,
        b: &GpuBuffer<T>,
        m: usize,
        k: usize,
        n: usize,
    ) -> Result<GpuBuffer<T>, GpuError> {
        if self.backend == GpuBackend::Cpu {
            return self.gemm_transpose_a_cpu_fallback(a, b, m, k, n);
        }
        let transpose = Transpose::A;
        self.on_device(
            F32Operation::Gemm { m, k, n, transpose },
            &[a, b],
            &[m * k, k * n],
            m * n,
        )
    }

    /// ReLU activation forward pass
    pub fn relu<T: GpuDataType>(&self, input: &GpuBuffer<T>) -> Result<GpuBuffer<T>, GpuError> {
        if self.backend == GpuBackend::Cpu {
            return self.relu_cpu_fallback(input);
        }
        let n = input.len();
        self.on_device(F32Operation::Relu { n }, &[input], &[n], n)
    }

    /// ReLU backward pass
    pub fn relu_backward<T: GpuDataType>(
        &self,
        grad_output: &GpuBuffer<T>,
        input: &GpuBuffer<T>,
    ) -> Result<GpuBuffer<T>, GpuError> {
        if self.backend == GpuBackend::Cpu {
            return self.relu_backward_cpu_fallback(grad_output, input);
        }
        let n = input.len();
        self.on_device(
            F32Operation::ReluBackward { n },
            &[grad_output, input],
            &[n, n],
            n,
        )
    }

    /// Sigmoid activation forward pass
    pub fn sigmoid<T: GpuDataType>(&self, input: &GpuBuffer<T>) -> Result<GpuBuffer<T>, GpuError> {
        if self.backend == GpuBackend::Cpu {
            return self.sigmoid_cpu_fallback(input);
        }
        let n = input.len();
        self.on_device(F32Operation::Sigmoid { n }, &[input], &[n], n)
    }

    /// Sigmoid backward pass
    pub fn sigmoid_backward<T: GpuDataType>(
        &self,
        grad_output: &GpuBuffer<T>,
        input: &GpuBuffer<T>,
    ) -> Result<GpuBuffer<T>, GpuError> {
        if self.backend == GpuBackend::Cpu {
            return self.sigmoid_backward_cpu_fallback(grad_output, input);
        }
        let n = input.len();
        self.on_device(
            F32Operation::SigmoidBackward { n },
            &[grad_output, input],
            &[n, n],
            n,
        )
    }

    /// Tanh activation forward pass
    pub fn tanh<T: GpuDataType>(&self, input: &GpuBuffer<T>) -> Result<GpuBuffer<T>, GpuError> {
        if self.backend == GpuBackend::Cpu {
            return self.tanh_cpu_fallback(input);
        }
        let n = input.len();
        self.on_device(F32Operation::Tanh { n }, &[input], &[n], n)
    }

    /// Tanh backward pass
    pub fn tanh_backward<T: GpuDataType>(
        &self,
        grad_output: &GpuBuffer<T>,
        input: &GpuBuffer<T>,
    ) -> Result<GpuBuffer<T>, GpuError> {
        if self.backend == GpuBackend::Cpu {
            return self.tanh_backward_cpu_fallback(grad_output, input);
        }
        let n = input.len();
        self.on_device(
            F32Operation::TanhBackward { n },
            &[grad_output, input],
            &[n, n],
            n,
        )
    }

    /// GELU activation forward pass
    pub fn gelu<T: GpuDataType>(&self, input: &GpuBuffer<T>) -> Result<GpuBuffer<T>, GpuError> {
        if self.backend == GpuBackend::Cpu {
            return self.gelu_cpu_fallback(input);
        }
        Err(GpuError::BackendNotSupported(self.backend))
    }

    /// GELU backward pass
    pub fn gelu_backward<T: GpuDataType>(
        &self,
        grad_output: &GpuBuffer<T>,
        input: &GpuBuffer<T>,
    ) -> Result<GpuBuffer<T>, GpuError> {
        if self.backend == GpuBackend::Cpu {
            return self.gelu_backward_cpu_fallback(grad_output, input);
        }
        Err(GpuError::BackendNotSupported(self.backend))
    }

    fn unsupported_type<T: GpuDataType>(&self) -> GpuError {
        if std::any::TypeId::of::<T>() == std::any::TypeId::of::<f64>() {
            GpuError::UnsupportedDataType(kernels::DataType::Float64)
        } else {
            GpuError::BackendNotSupported(self.backend)
        }
    }

    /// Runs an operation on the device of a backend that is not the CPU.
    fn on_device<T: GpuDataType>(
        &self,
        operation: F32Operation,
        inputs: &[&GpuBuffer<T>],
        lengths: &[usize],
        output: usize,
    ) -> Result<GpuBuffer<T>, GpuError> {
        if std::any::TypeId::of::<T>() != std::any::TypeId::of::<f32>() {
            return Err(self.unsupported_type::<T>());
        }
        if output == 0 {
            return Err(GpuError::InvalidParameter(
                "an operation without elements".into(),
            ));
        }
        for (buffer, &length) in inputs.iter().zip(lengths) {
            if buffer.len() != length || length == 0 {
                return Err(GpuError::InvalidParameter(format!(
                    "a buffer has {} elements, and the operation needs {length}",
                    buffer.len()
                )));
            }
        }
        let buffers: Vec<&Arc<dyn GpuBufferImpl>> = inputs.iter().map(|b| &b.inner).collect();
        match self.inner.compute_f32(&operation, &buffers) {
            Some(result) => Ok(GpuBuffer::new(result?, output)),
            None => Err(GpuError::BackendNotSupported(self.backend)),
        }
    }

    fn reduce_axis<T: GpuDataType>(
        &self,
        buffer: &GpuBuffer<T>,
        shape: &[usize],
        axis: usize,
        kind: Fold,
    ) -> Result<GpuBuffer<T>, GpuError> {
        let Some(&length) = shape.get(axis) else {
            return Err(GpuError::InvalidParameter(format!(
                "Axis {axis} out of bounds for shape {shape:?}"
            )));
        };
        let outer: usize = shape[..axis].iter().product();
        let inner: usize = shape[axis + 1..].iter().product();
        let operation = F32Operation::ReduceAxis {
            outer,
            length,
            inner,
            kind,
        };
        self.on_device(
            operation,
            &[buffer],
            &[outer * length * inner],
            outer * inner,
        )
    }
}

/// Which factor of a matrix product is transposed
#[derive(Debug, Clone, Copy)]
pub(crate) enum Transpose {
    None,
    A,
    B,
}

/// How a reduction joins the elements
#[derive(Debug, Clone, Copy)]
pub(crate) enum Fold {
    Sum,
    Max,
    Min,
}

/// The operations of [`GpuContext`] that a backend can implement for `f32`
#[derive(Debug, Clone, Copy)]
pub(crate) enum F32Operation {
    /// Products of matrices, `m * k` times `k * n` after the transposition
    Gemm {
        m: usize,
        k: usize,
        n: usize,
        transpose: Transpose,
    },
    Relu {
        n: usize,
    },
    ReluBackward {
        n: usize,
    },
    Sigmoid {
        n: usize,
    },
    SigmoidBackward {
        n: usize,
    },
    Tanh {
        n: usize,
    },
    TanhBackward {
        n: usize,
    },
    Scale {
        n: usize,
        factor: f32,
    },
    Reduce {
        n: usize,
        kind: Fold,
    },
    /// Reduction of the middle axis of `outer * length * inner` elements
    ReduceAxis {
        outer: usize,
        length: usize,
        inner: usize,
        kind: Fold,
    },
}
