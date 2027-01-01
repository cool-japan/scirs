//! Quantization types and enums
//!
//! This module contains the core types used throughout the quantization system,
//! including quantization methods, parameters, and data types.

/// Supported methods of quantization
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum QuantizationMethod {
    /// Uniform quantization maps the input range to uniform discrete levels
    /// with equal spacing between consecutive levels
    Uniform,

    /// Symmetric quantization is centered around zero and has equal positive and
    /// negative ranges, making it suitable for weight matrices
    Symmetric,

    /// Affine quantization uses the formula q = scale * (x - zero_point)
    /// allowing better representation of asymmetric distributions
    Affine,

    /// Power-of-two quantization uses powers of 2 for the scale factor,
    /// enabling efficient implementation with bitshifts
    PowerOfTwo,

    /// Int4 quantization uses 4-bit signed integers, packing two values into each byte
    /// for memory efficiency. This is useful for model compression in ML applications.
    Int4,

    /// UInt4 quantization uses 4-bit unsigned integers, packing two values into each byte.
    /// This provides a positive-only range with maximum memory efficiency.
    UInt4,

    /// Float16 quantization uses IEEE 754 16-bit half-precision floating point format.
    /// It provides a good balance between precision and memory efficiency for ML models.
    Float16,

    /// BFloat16 quantization uses the "brain floating point" 16-bit format,
    /// which has the same exponent size as f32 but fewer mantissa bits.
    /// This is especially well-suited for deep learning applications.
    BFloat16,

    /// Per-channel symmetric quantization applies different symmetric quantization
    /// parameters to each channel (column), improving accuracy for matrices with
    /// varying distributions across channels.
    PerChannelSymmetric,

    /// Per-channel affine quantization applies different affine quantization
    /// parameters to each channel (column), allowing for better representation of
    /// asymmetric distributions that vary by channel.
    PerChannelAffine,
}

/// Parameters for the quantization process
#[derive(Debug, Clone)]
pub struct QuantizationParams {
    /// The number of bits used for quantization; integer codes have 2 to 8
    pub bits: u8,

    /// The scale factor used to convert between quantized and float values
    /// For per-channel quantization, this is the default scale for debugging
    pub scale: f32,

    /// The code that stands for zero (affine methods) or for `min_val`
    /// (`Uniform` and `PowerOfTwo`). The codes are signed, so that `bits` bits
    /// cover `-2^(bits-1) ..= 2^(bits-1) - 1`.
    /// For per-channel quantization, this is the default zero point for debugging
    pub zero_point: i32,

    /// The minimum value of the original data
    /// For per-channel quantization, this is across all channels
    pub min_val: f32,

    /// The maximum value of the original data
    /// For per-channel quantization, this is across all channels
    pub max_val: f32,

    /// The quantization method used
    pub method: QuantizationMethod,

    /// The data type used for storage
    pub data_type: QuantizedDataType,

    /// Per-channel scale factors (only used for per-channel quantization)
    pub channel_scales: Option<Vec<f32>>,

    /// Per-channel zero points (only used for per-channel affine quantization)
    pub channel_zero_points: Option<Vec<i32>>,
}

/// The storage type used for quantized data
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum QuantizedDataType {
    /// 8-bit signed integers
    Int8,
    /// 4-bit signed integers (packed into i8 array)
    Int4,
    /// 4-bit unsigned integers (packed into i8 array)
    UInt4,
    /// 16-bit IEEE 754 half-precision floating point (f16)
    Float16,
    /// 16-bit Brain floating point (bf16)
    BFloat16,
}

/// How one channel of the data is coded: `value = origin + scale * (code - zero_point)`.
#[derive(Debug, Clone, Copy)]
pub(crate) struct Coding {
    origin: f64,
    scale: f64,
    zero_point: f64,
    lowest: f64,
    highest: f64,
}

impl Coding {
    /// The closest code, as it is stored.
    pub(crate) fn encode(&self, value: f32) -> i8 {
        ((f64::from(value) - self.origin) / self.scale + self.zero_point)
            .round()
            .clamp(self.lowest, self.highest) as i8
    }

    pub(crate) fn decode(&self, code: i8) -> f32 {
        (self.origin + self.scale * (f64::from(code) - self.zero_point)) as f32
    }
}

/// Number of bits that the codes of a method have.
pub(crate) fn code_bits(bits: u8, method: QuantizationMethod) -> u8 {
    match method {
        QuantizationMethod::Int4 | QuantizationMethod::UInt4 => 4,
        _ => bits.clamp(2, 8),
    }
}

/// The code of zero if `min_val` has the lowest code.
pub(crate) fn affine_zero_point(min_val: f32, scale: f32, bits: u8) -> i32 {
    let steps = (-f64::from(min_val) / f64::from(scale)).round() as i32;
    steps.saturating_sub(1 << (bits - 1))
}

/// Scale and zero point for the values from `min_val` to `max_val`.
pub(crate) fn scale_and_zero_point(
    min_val: f32,
    max_val: f32,
    bits: u8,
    method: QuantizationMethod,
) -> (f32, i32) {
    let bits = code_bits(bits, method);
    let steps = (f64::from((1u32 << bits) - 1)) as f32;
    let half = 1i32 << (bits - 1);
    let usable = |scale: f32| {
        if scale > 0.0 && scale.is_finite() {
            scale
        } else {
            1.0
        }
    };
    let range = usable((max_val - min_val) / steps);
    match method {
        QuantizationMethod::Uniform => (range, -half),
        QuantizationMethod::PowerOfTwo => (range.log2().ceil().exp2(), -half),
        QuantizationMethod::Affine | QuantizationMethod::PerChannelAffine => {
            (range, affine_zero_point(min_val, range, bits))
        }
        // `min_val` is exact; the zero point is for information.
        QuantizationMethod::UInt4 => (
            range,
            (-f64::from(min_val) / f64::from(range)).round() as i32,
        ),
        QuantizationMethod::Symmetric
        | QuantizationMethod::Int4
        | QuantizationMethod::PerChannelSymmetric => {
            let largest = max_val.abs().max(min_val.abs());
            (usable(largest / (half - 1) as f32), 0)
        }
        QuantizationMethod::Float16 | QuantizationMethod::BFloat16 => (1.0, 0),
    }
}

impl QuantizationParams {
    /// The coding of a channel, which is a column of a matrix. Parameters
    /// without values for single channels hold for all of them.
    pub(crate) fn coding(&self, channel: usize) -> Coding {
        let of_channel =
            |values: &Option<Vec<i32>>| values.as_ref().and_then(|v| v.get(channel).copied());
        let scale = self
            .channel_scales
            .as_ref()
            .and_then(|s| s.get(channel).copied())
            .unwrap_or(self.scale);
        let (origin, zero_point) = match self.method {
            QuantizationMethod::Uniform | QuantizationMethod::PowerOfTwo => {
                (self.min_val, self.zero_point)
            }
            QuantizationMethod::UInt4 => (self.min_val, 0),
            QuantizationMethod::Affine => (0.0, self.zero_point),
            QuantizationMethod::PerChannelAffine => (
                0.0,
                of_channel(&self.channel_zero_points).unwrap_or(self.zero_point),
            ),
            _ => (0.0, 0),
        };
        let (lowest, highest) = if self.method == QuantizationMethod::UInt4 {
            (0.0, 15.0)
        } else {
            let half = f64::from(1u32 << (code_bits(self.bits, self.method) - 1));
            (-half, half - 1.0)
        };
        Coding {
            origin: f64::from(origin),
            scale: f64::from(scale),
            zero_point: f64::from(zero_point),
            lowest,
            highest,
        }
    }
}

/// The code number `index` of a row of codes with four bits, the first of which
/// is in the upper half of a byte.
pub(crate) fn unpack(bytes: impl Fn(usize) -> i8, index: usize, signed: bool) -> i8 {
    let byte = bytes(index / 2);
    let shifted = if index.is_multiple_of(2) {
        byte
    } else {
        byte << 4
    };
    if signed {
        shifted >> 4
    } else {
        (shifted >> 4) & 0x0F
    }
}

/// The opposite of [`unpack`].
pub(crate) fn pack(codes: &[i8]) -> Vec<i8> {
    codes
        .chunks(2)
        .map(|pair| (pair[0] << 4) | (pair.get(1).copied().unwrap_or(0) & 0x0F))
        .collect()
}
