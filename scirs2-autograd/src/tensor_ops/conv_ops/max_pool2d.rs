use super::*;

pub struct MaxPool2D {
    pub pad: usize,
    pub stride: usize,
    pub size: usize,
}

/// Recomputes the arg-max index map of `max_pool2d`.
///
/// `MaxPool2D::compute` emits it as its *second* output, but the evaluator only keeps
/// output 0, so `nth_tensor(y, 1)` handed the pooled maxima to `MaxPool2DGrad` as if they
/// were flat indices — scattering every cotangent to an arbitrary position.
pub struct MaxPool2DArgmax {
    pub pad: usize,
    pub stride: usize,
    pub size: usize,
}

pub struct MaxPool2DGrad {
    pad: usize,
    stride: usize,
    size: usize,
}

pub struct MaxPool2DGradGrad {
    pad: usize,
    stride: usize,
    size: usize,
}

macro_rules! impl_max_pool {
    ($t:ty, $i:ident) => {
        #[allow(clippy::too_many_arguments)]
        unsafe fn $i<T: Float>(
            input: *const T,
            pad: usize,
            xh: usize,
            xw: usize,
            yh: usize,
            yw: usize,
            ch: usize,
            batch: usize,
            size: usize,
            stride: usize,
        ) -> (Vec<T>, Vec<T>) {
            let all_len_y = batch * ch * yh * yw;
            let mut indices = vec![T::zero(); all_len_y];
            let mut output = vec![T::zero(); all_len_y];
            for b in 0..batch {
                for c in 0..ch {
                    let c_base = xh * (c + b * ch);
                    for i in 0..yh {
                        let i_base = yw * (i + yh * (c + b * ch));
                        // The part of the window that is inside of the image
                        let h_start = (i * stride).saturating_sub(pad);
                        let h_end = (i * stride + size).saturating_sub(pad).min(xh);
                        for j in 0..yw {
                            let mut max = T::min_value();
                            let mut max_i = 0; // default
                            let w_start = (j * stride).saturating_sub(pad);
                            let w_end = (j * stride + size).saturating_sub(pad).min(xw);
                            // in a window
                            for h in h_start..h_end {
                                let rows = xw * (h + c_base);
                                for w in w_start..w_end {
                                    let index = w + rows;
                                    let val = *input.add(index);
                                    if val > max {
                                        max_i = index;
                                        max = val;
                                    }
                                }
                            }
                            let out_index = j + i_base;
                            *output.get_unchecked_mut(out_index) = max;
                            *indices.get_unchecked_mut(out_index) =
                                *(&(max_i as $t) as *const $t as *const T)
                        }
                    }
                }
            }
            // Output and indices already have the correct length
            (output, indices)
        }
    };
}

impl_max_pool!(f32, max_pool_f32);
impl_max_pool!(f64, max_pool_f64);

#[test]
#[allow(dead_code)]
fn test_max_pool() {
    let x = [0., 1., 2., 5., 4., 3., 6., 7., 8.];
    let (output, argmax) = unsafe {
        max_pool_f64(
            x.as_ptr(),
            0, // pad
            3,
            3, // h, w
            2,
            2, // out_h, out_w
            1, // c
            1, // batch
            2, // size
            1, // stride
        )
    };
    assert_eq!(output, vec![5., 4., 7., 8.]);
    assert_eq!(argmax, vec![3., 4., 7., 8.]);
}

macro_rules! impl_max_pool_grad {
    ($t:ty, $i:ident) => {
        #[allow(clippy::too_many_arguments)]
        fn $i<T: Float>(
            batch: usize,
            mut gy: *const T,
            xh: usize,
            xw: usize,
            yh: usize,
            yw: usize,
            c: usize,
            mut argmax: *const $t,
        ) -> Vec<T> {
            let mut ret = vec![T::zero(); batch * c * xh * xw];
            let gx = ret.as_mut_ptr();
            for _ in 0..yh * yw * c * batch {
                unsafe {
                    *gx.offset(*argmax as isize) += *gy;
                    argmax = argmax.offset(1);
                    gy = gy.offset(1);
                }
            }
            ret
        }
    };
}

macro_rules! impl_max_pool_grad_grad {
    ($t:ty, $i:ident) => {
        unsafe fn $i<T: Float>(
            ggx: *const T,
            yh: usize,
            yw: usize,
            c: usize,
            batch: usize,
            mut argmax: *const $t,
        ) -> Vec<T> {
            let len = yh * yw * c * batch;
            let mut ret = Vec::with_capacity(len);
            let mut ggy = ret.as_mut_ptr();
            for _ in 0..len {
                *ggy = *ggx.offset(*argmax as isize);
                ggy = ggy.offset(1);
                argmax = argmax.offset(1);
            }
            ret.set_len(len);
            ret
        }
    };
}

impl_max_pool_grad!(f32, max_pool_grad_f32);
impl_max_pool_grad!(f64, max_pool_grad_f64);
impl_max_pool_grad_grad!(f32, max_pool_grad_grad_f32);
impl_max_pool_grad_grad!(f64, max_pool_grad_grad_f64);

impl<T: Float> crate::op::Op<T> for MaxPool2D {
    fn compute(&self, ctx: &mut crate::op::ComputeContext<T>) -> Result<(), crate::op::OpError> {
        let x = &ctx.input(0);
        let xshape = x.shape();
        let batch = xshape[0];
        let c = xshape[1];
        let xh = xshape[2];
        let xw = xshape[3];

        let copied_x;
        let x = if x.is_standard_layout() {
            x.as_ptr()
        } else {
            copied_x = ndarray_ext::deep_copy(x);
            copied_x.as_ptr()
        };

        let yh = (xh + 2 * self.pad - self.size) / self.stride + 1;
        let yw = (xw + 2 * self.pad - self.size) / self.stride + 1;
        let (output, indices) = unsafe {
            if same_type::<T, f32>() {
                max_pool_f32(
                    x,
                    self.pad,
                    xh,
                    xw,
                    yh,
                    yw,
                    c,
                    batch,
                    self.size,
                    self.stride,
                )
            } else if same_type::<T, f64>() {
                max_pool_f64(
                    x,
                    self.pad,
                    xh,
                    xw,
                    yh,
                    yw,
                    c,
                    batch,
                    self.size,
                    self.stride,
                )
            } else {
                return Err(op::OpError::TypeUnsupported(
                    "MaxPool supports only f32 and f64".to_string(),
                ));
            }
        };
        unsafe {
            let output = NdArray::from_shape_vec_unchecked(
                scirs2_core::ndarray::IxDyn(&[batch, c, yh, yw]),
                output,
            );
            let indices = NdArray::from_shape_vec_unchecked(
                scirs2_core::ndarray::IxDyn(&[batch, c, yh, yw]),
                indices,
            );
            ctx.append_output(output);
            ctx.append_output(indices);
        }
        Ok(())
    }

    fn grad(&self, ctx: &mut crate::op::GradientContext<T>) {
        let gy = &ctx.output_grad();
        let x = ctx.input(0);
        // NOTE: NOT `nth_tensor(y, 1)` — see `MaxPool2DArgmax`.
        let indices = Tensor::builder(ctx.graph())
            .append_input(x, false)
            .set_differentiable(false)
            .build(MaxPool2DArgmax {
                pad: self.pad,
                stride: self.stride,
                size: self.size,
            });
        let gx = Tensor::builder(ctx.graph())
            .append_input(gy, false)
            .append_input(indices, false)
            .append_input(x, false)
            .build(MaxPool2DGrad {
                pad: self.pad,
                stride: self.stride,
                size: self.size,
            });
        ctx.append_input_grad(0, Some(gx));
    }
}

impl<T: Float> crate::op::Op<T> for MaxPool2DArgmax {
    fn compute(&self, ctx: &mut crate::op::ComputeContext<T>) -> Result<(), crate::op::OpError> {
        let x = &ctx.input(0);
        let xshape = x.shape();
        if xshape.len() != 4 {
            return Err(op::OpError::IncompatibleShape(
                "MaxPool2DArgmax expects a 4-D input".to_string(),
            ));
        }
        let batch = xshape[0];
        let c = xshape[1];
        let xh = xshape[2];
        let xw = xshape[3];

        let copied_x;
        let x_ptr = if x.is_standard_layout() {
            x.as_ptr()
        } else {
            copied_x = ndarray_ext::deep_copy(x);
            copied_x.as_ptr()
        };

        let yh = (xh + 2 * self.pad - self.size) / self.stride + 1;
        let yw = (xw + 2 * self.pad - self.size) / self.stride + 1;
        let (_out, indices) = unsafe {
            if same_type::<T, f32>() {
                max_pool_f32(
                    x_ptr,
                    self.pad,
                    xh,
                    xw,
                    yh,
                    yw,
                    c,
                    batch,
                    self.size,
                    self.stride,
                )
            } else if same_type::<T, f64>() {
                max_pool_f64(
                    x_ptr,
                    self.pad,
                    xh,
                    xw,
                    yh,
                    yw,
                    c,
                    batch,
                    self.size,
                    self.stride,
                )
            } else {
                return Err(op::OpError::TypeUnsupported(
                    "MaxPool supports only f32 and f64".to_string(),
                ));
            }
        };
        let indices = unsafe {
            NdArray::from_shape_vec_unchecked(
                scirs2_core::ndarray::IxDyn(&[batch, c, yh, yw]),
                indices,
            )
        };
        ctx.append_output(indices);
        Ok(())
    }

    fn grad(&self, ctx: &mut crate::op::GradientContext<T>) {
        // The arg-max index map is piecewise constant in `x`: no gradient.
        ctx.append_input_grad(0, None);
    }
}

impl<T: Float> crate::op::Op<T> for MaxPool2DGrad {
    fn compute(&self, ctx: &mut crate::op::ComputeContext<T>) -> Result<(), crate::op::OpError> {
        let gy = &ctx.input(0);
        let argmax = &ctx.input(1);
        let gyshape = gy.shape();
        let batch = gyshape[0];
        let c = gyshape[1];
        let yh = gyshape[2];
        let yw = gyshape[3];

        let copied_gy;
        let gy = if gy.is_standard_layout() {
            gy.as_ptr()
        } else {
            copied_gy = ndarray_ext::deep_copy(gy);
            copied_gy.as_ptr()
        };

        // The indices count the elements of the image, whose size does not follow from that of the
        // output: the last rows and columns may be in no window.
        let x = ctx.input(2);
        let (xh, xw) = (x.shape()[2], x.shape()[3]);
        let gx = if same_type::<T, f32>() {
            max_pool_grad_f32(batch, gy, xh, xw, yh, yw, c, argmax.as_ptr() as *const f32)
        } else if same_type::<T, f64>() {
            max_pool_grad_f64(batch, gy, xh, xw, yh, yw, c, argmax.as_ptr() as *const f64)
        } else {
            return Err(op::OpError::TypeUnsupported(
                "MaxPool2DGrad supports only f32 and f64".to_string(),
            ));
        };
        unsafe {
            let gx = NdArray::from_shape_vec_unchecked(
                scirs2_core::ndarray::IxDyn(&[batch, c, xh, xw]),
                gx,
            );
            ctx.append_output(gx);
        }
        Ok(())
    }

    fn grad(&self, ctx: &mut crate::op::GradientContext<T>) {
        let ggx = &ctx.output_grad();
        let argmax = &ctx.input(1);
        let ggy = Tensor::builder(ctx.graph())
            .append_input(ggx, false)
            .append_input(argmax, false)
            .build(MaxPool2DGradGrad {
                pad: self.pad,
                stride: self.stride,
                size: self.size,
            });
        ctx.append_input_grad(0, Some(ggy));
        ctx.append_input_grad(1, None);
        ctx.append_input_grad(2, None);
    }
}

impl<T: Float> crate::op::Op<T> for MaxPool2DGradGrad {
    fn compute(&self, ctx: &mut crate::op::ComputeContext<T>) -> Result<(), crate::op::OpError> {
        let ggx = &ctx.input(0);
        let xshape = ggx.shape();

        let copied_ggx;
        let ggx = if ggx.is_standard_layout() {
            ggx.as_ptr()
        } else {
            copied_ggx = ndarray_ext::deep_copy(ggx);
            copied_ggx.as_ptr()
        };

        let batch = xshape[0];
        let c = xshape[1];
        let xh = xshape[2];
        let xw = xshape[3];
        let yh = (xh + 2 * self.pad - self.size) / self.stride + 1;
        let yw = (xw + 2 * self.pad - self.size) / self.stride + 1;
        let argmax = &ctx.input(1);
        let ggy = unsafe {
            let ggy = if same_type::<T, f32>() {
                max_pool_grad_grad_f32(ggx, yh, yw, c, batch, argmax.as_ptr() as *const f32)
            } else if same_type::<T, f64>() {
                max_pool_grad_grad_f64(ggx, yh, yw, c, batch, argmax.as_ptr() as *const f64)
            } else {
                return Err(op::OpError::TypeUnsupported(
                    "MaxPool2DGradGrad supports only f32 and f64".to_string(),
                ));
            };
            NdArray::from_shape_vec_unchecked(scirs2_core::ndarray::IxDyn(&[batch, c, yh, yw]), ggy)
        };
        ctx.append_output(ggy);
        Ok(())
    }

    fn grad(&self, ctx: &mut crate::op::GradientContext<T>) {
        crate::tensor_ops::matrix_calculus::append_unsupported_grad(
            ctx,
            "max_pool2d: differentiation of the third order is not implemented".into(),
        );
    }
}
