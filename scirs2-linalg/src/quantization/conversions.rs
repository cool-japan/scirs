//! Quantization conversion functions
//!
//! This module contains functions for converting between floating-point and quantized data,
//! including matrix and vector quantization/dequantization and fake quantization.

use half::{bf16, f16};
use scirs2_core::ndarray::{Array1, Array2, ArrayView1, ArrayView2};
use scirs2_core::numeric::{AsPrimitive, Float, FromPrimitive};
use std::fmt::Debug;

use super::matrix::{QuantizedData2D, QuantizedMatrix};
use super::types::{
    code_bits, pack, scale_and_zero_point, QuantizationMethod, QuantizationParams,
    QuantizedDataType,
};
use super::vector::{QuantizedData1D, QuantizedVector};

/// Quantize a floating-point matrix to a lower precision representation
///
/// # Arguments
///
/// * `matrix` - The input matrix to quantize
/// * `bits` - The number of bits to use for quantization (2 to 8; others are
///   taken as the closest of these)
/// * `method` - The quantization method to use
///
/// # Returns
///
/// A tuple containing the quantized matrix and the quantization parameters
///
/// # Notes
///
/// The methods per channel give what `quantize_matrix_per_channel` gives.
#[allow(dead_code)]
pub fn quantize_matrix<F>(
    matrix: &ArrayView2<F>,
    bits: u8,
    method: QuantizationMethod,
) -> (QuantizedMatrix, QuantizationParams)
where
    F: Float + Debug + AsPrimitive<f32> + FromPrimitive,
    f32: AsPrimitive<F>,
{
    if matches!(
        method,
        QuantizationMethod::PerChannelSymmetric | QuantizationMethod::PerChannelAffine
    ) {
        return quantize_matrix_per_channel(matrix, bits, method);
    }
    let shape = matrix.dim();
    let values: Array2<f32> = matrix.mapv(|v| v.as_());
    let params = fit_params(values.iter().copied(), bits, method);
    let quantized = match method {
        QuantizationMethod::Float16 => QuantizedMatrix::new_f16(values.mapv(f16::from_f32), shape),
        QuantizationMethod::BFloat16 => {
            QuantizedMatrix::new_bf16(values.mapv(bf16::from_f32), shape)
        }
        _ => {
            let coding = params.coding(0);
            let codes = values.mapv(|v| coding.encode(v));
            let data = if params.data_type == QuantizedDataType::Int8 {
                codes
            } else {
                let mut packed = Array2::zeros((shape.0, shape.1.div_ceil(2)));
                for (mut target, row) in packed.rows_mut().into_iter().zip(codes.rows()) {
                    for (byte, value) in target.iter_mut().zip(pack(&row.to_vec())) {
                        *byte = value;
                    }
                }
                packed
            };
            QuantizedMatrix::new_i8(data, shape, params.data_type.clone())
        }
    };
    (quantized, params)
}

/// Quantize a floating-point matrix using per-channel quantization
///
/// This applies different quantization parameters to each column of the matrix,
/// which can significantly improve accuracy when the value distributions vary
/// across channels (like in neural network weights).
///
/// # Arguments
///
/// * `matrix` - The input matrix to quantize
/// * `bits` - The number of bits to use for quantization (2 to 8; others are
///   taken as the closest of these)
/// * `method` - Must be either PerChannelSymmetric or PerChannelAffine
///
/// # Returns
///
/// A tuple containing the quantized matrix and the quantization parameters
///
/// # Panics
///
/// This function will panic if the method is not PerChannelSymmetric or PerChannelAffine
#[allow(dead_code)]
pub fn quantize_matrix_per_channel<F>(
    matrix: &ArrayView2<F>,
    bits: u8,
    method: QuantizationMethod,
) -> (QuantizedMatrix, QuantizationParams)
where
    F: Float + Debug + AsPrimitive<f32> + FromPrimitive,
    f32: AsPrimitive<F>,
{
    // Verify method is per-channel
    assert!(
        method == QuantizationMethod::PerChannelSymmetric
            || method == QuantizationMethod::PerChannelAffine,
        "quantize_matrix_per_channel requires PerChannelSymmetric or PerChannelAffine method, got {method:?}"
    );

    let shape = matrix.dim();
    let num_channels = shape.1;
    let mut min_val = f32::INFINITY;
    let mut max_val = f32::NEG_INFINITY;
    let (channel_scales, channel_zero_points): (Vec<f32>, Vec<i32>) = matrix
        .columns()
        .into_iter()
        .map(|column| {
            let (low, high) = finite_range(column.iter().map(|v| v.as_()));
            min_val = min_val.min(low);
            max_val = max_val.max(high);
            scale_and_zero_point(low, high, bits, method)
        })
        .unzip();

    // Averages, for display
    let count = num_channels.max(1) as f32;
    let scale = channel_scales.iter().sum::<f32>() / count;
    let zero_point = (channel_zero_points.iter().map(|&z| z as f32).sum::<f32>() / count).round();
    let params = QuantizationParams {
        bits: code_bits(bits, method),
        scale,
        zero_point: zero_point as i32,
        min_val,
        max_val,
        method,
        data_type: QuantizedDataType::Int8,
        channel_scales: Some(channel_scales),
        channel_zero_points: Some(channel_zero_points),
    };
    let codings: Vec<_> = (0..num_channels).map(|c| params.coding(c)).collect();
    let codes = Array2::from_shape_fn(shape, |(i, j)| codings[j].encode(matrix[[i, j]].as_()));
    (
        QuantizedMatrix::new_i8(codes, shape, QuantizedDataType::Int8),
        params,
    )
}

/// Dequantize a matrix back to floating-point
///
/// # Arguments
///
/// * `quantized` - The quantized matrix
/// * `params` - The quantization parameters
///
/// # Returns
///
/// The dequantized matrix
#[allow(dead_code)]
pub fn dequantize_matrix(quantized: &QuantizedMatrix, params: &QuantizationParams) -> Array2<f32> {
    match &quantized.data {
        QuantizedData2D::Float16(data) => data.mapv(f16::to_f32),
        QuantizedData2D::BFloat16(data) => data.mapv(bf16::to_f32),
        QuantizedData2D::Int8(_) => {
            let codings: Vec<_> = (0..quantized.ncols()).map(|c| params.coding(c)).collect();
            Array2::from_shape_fn(quantized.shape(), |(i, j)| {
                codings[j].decode(quantized.get_i8(i, j))
            })
        }
    }
}

/// Quantize a floating-point vector to a lower precision representation
///
/// # Arguments
///
/// * `vector` - The input vector to quantize
/// * `bits` - The number of bits to use for quantization (2 to 8; others are
///   taken as the closest of these)
/// * `method` - The quantization method to use
///
/// # Returns
///
/// A tuple containing the quantized vector and the quantization parameters
pub fn quantize_vector<F>(
    vector: &ArrayView1<F>,
    bits: u8,
    method: QuantizationMethod,
) -> (QuantizedVector, QuantizationParams)
where
    F: Float + Debug + AsPrimitive<f32> + FromPrimitive,
    f32: AsPrimitive<F>,
{
    let length = vector.len();
    let values: Array1<f32> = vector.mapv(|v| v.as_());
    let params = fit_params(values.iter().copied(), bits, method);
    let quantized = match method {
        QuantizationMethod::Float16 => QuantizedVector::new_f16(values.mapv(f16::from_f32), length),
        QuantizationMethod::BFloat16 => {
            QuantizedVector::new_bf16(values.mapv(bf16::from_f32), length)
        }
        _ => {
            let coding = params.coding(0);
            let codes = values.mapv(|v| coding.encode(v));
            let data = if params.data_type == QuantizedDataType::Int8 {
                codes
            } else {
                Array1::from_vec(pack(&codes.to_vec()))
            };
            QuantizedVector::new_i8(data, length, params.data_type.clone())
        }
    };
    (quantized, params)
}

/// Smallest and largest finite value. A single value has an exact code if the
/// range goes from there to zero.
pub(super) fn finite_range(values: impl Iterator<Item = f32>) -> (f32, f32) {
    let (low, high) = values
        .filter(|v| v.is_finite())
        .fold((f32::INFINITY, f32::NEG_INFINITY), |(low, high), v| {
            (low.min(v), high.max(v))
        });
    if low > high || (low == high && low == 0.0) {
        (0.0, 1.0)
    } else if low == high {
        (low.min(0.0), low.max(0.0))
    } else {
        (low, high)
    }
}

/// Parameters of a method that treats all values alike. A vector is one channel
/// for the methods per channel.
pub(super) fn fit_params(
    values: impl Iterator<Item = f32>,
    bits: u8,
    method: QuantizationMethod,
) -> QuantizationParams {
    let (min_val, max_val) = finite_range(values);
    let (scale, zero_point) = scale_and_zero_point(min_val, max_val, bits, method);
    let data_type = match method {
        QuantizationMethod::Int4 => QuantizedDataType::Int4,
        QuantizationMethod::UInt4 => QuantizedDataType::UInt4,
        QuantizationMethod::Float16 => QuantizedDataType::Float16,
        QuantizationMethod::BFloat16 => QuantizedDataType::BFloat16,
        _ => QuantizedDataType::Int8,
    };
    let per_channel = matches!(
        method,
        QuantizationMethod::PerChannelSymmetric | QuantizationMethod::PerChannelAffine
    );
    let bits = match method {
        QuantizationMethod::Float16 | QuantizationMethod::BFloat16 => 16,
        _ => code_bits(bits, method),
    };
    QuantizationParams {
        bits,
        scale,
        zero_point,
        min_val,
        max_val,
        method,
        data_type,
        channel_scales: per_channel.then(|| vec![scale]),
        channel_zero_points: per_channel.then(|| vec![zero_point]),
    }
}

/// Dequantize a vector back to floating-point (public API version)
///
/// # Arguments
///
/// * `quantized` - The quantized vector
/// * `params` - The quantization parameters
///
/// # Returns
///
/// The dequantized vector
pub fn dequantize_vector_public(
    quantized: &QuantizedVector,
    params: &QuantizationParams,
) -> Array1<f32> {
    match &quantized.data {
        QuantizedData1D::Float16(data) => data.mapv(f16::to_f32),
        QuantizedData1D::BFloat16(data) => data.mapv(bf16::to_f32),
        QuantizedData1D::Int8(_) => {
            let coding = params.coding(0);
            Array1::from_shape_fn(quantized.len(), |i| coding.decode(quantized.get_i8(i)))
        }
    }
}

/// Apply fake quantization to a floating-point matrix
///
/// Fake quantization simulates the effect of quantization without actually storing
/// the data in a lower-precision format. This is useful for quantization-aware training.
///
/// # Arguments
///
/// * `matrix` - The input matrix to apply fake quantization to
/// * `bits` - The number of bits to use for quantization (2 to 8; others are
///   taken as the closest of these)
/// * `method` - The quantization method to use
///
/// # Returns
///
/// The matrix after applying fake quantization
pub fn fake_quantize<F>(matrix: &ArrayView2<F>, bits: u8, method: QuantizationMethod) -> Array2<F>
where
    F: Float + Debug + AsPrimitive<f32> + FromPrimitive,
    f32: AsPrimitive<F>,
{
    // For Int4 and UInt4, we don't need the bits parameter
    let (quantized, params) = quantize_matrix(matrix, bits, method);
    let dequantized = dequantize_matrix(&quantized, &params);

    // Convert back to original type
    dequantized.mapv(|v| v.as_())
}

/// Apply fake quantization to a floating-point vector
///
/// Fake quantization simulates the effect of quantization without actually storing
/// the data in a lower-precision format. This is useful for quantization-aware training.
///
/// # Arguments
///
/// * `vector` - The input vector to apply fake quantization to
/// * `bits` - The number of bits to use for quantization (2 to 8; others are
///   taken as the closest of these)
/// * `method` - The quantization method to use
///
/// # Returns
///
/// The vector after applying fake quantization
pub fn fake_quantize_vector<F>(
    vector: &ArrayView1<F>,
    bits: u8,
    method: QuantizationMethod,
) -> Array1<F>
where
    F: Float + Debug + AsPrimitive<f32> + FromPrimitive,
    f32: AsPrimitive<F>,
{
    // For Int4 and UInt4, we don't need the bits parameter
    let (quantized, params) = quantize_vector(vector, bits, method);
    let dequantized = dequantize_vector_public(&quantized, &params);

    // Convert back to original type
    dequantized.mapv(|v| v.as_())
}
