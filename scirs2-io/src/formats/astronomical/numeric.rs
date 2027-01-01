//! Pixel types and the conversion of stored values to physical values

use super::header::FitsHeader;
use crate::error::{IoError, Result};
use byteorder::{BigEndian, ReadBytesExt, WriteBytesExt};
use std::io::{Read, Write};

/// FITS data types
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum FitsDataType {
    /// 8-bit unsigned integer
    UInt8,
    /// 16-bit signed integer
    Int16,
    /// 32-bit signed integer
    Int32,
    /// 64-bit signed integer
    Int64,
    /// 32-bit floating point
    Float32,
    /// 64-bit floating point
    Float64,
}

impl FitsDataType {
    /// Get size in bytes
    pub fn byte_size(&self) -> usize {
        match self {
            FitsDataType::UInt8 => 1,
            FitsDataType::Int16 => 2,
            FitsDataType::Int32 => 4,
            FitsDataType::Int64 => 8,
            FitsDataType::Float32 => 4,
            FitsDataType::Float64 => 8,
        }
    }

    /// Get BITPIX value
    pub fn bitpix(&self) -> i32 {
        match self {
            FitsDataType::UInt8 => 8,
            FitsDataType::Int16 => 16,
            FitsDataType::Int32 => 32,
            FitsDataType::Int64 => 64,
            FitsDataType::Float32 => -32,
            FitsDataType::Float64 => -64,
        }
    }

    /// From BITPIX value
    pub fn frombitpix(bitpix: i32) -> Result<Self> {
        match bitpix {
            8 => Ok(FitsDataType::UInt8),
            16 => Ok(FitsDataType::Int16),
            32 => Ok(FitsDataType::Int32),
            64 => Ok(FitsDataType::Int64),
            -32 => Ok(FitsDataType::Float32),
            -64 => Ok(FitsDataType::Float64),
            _ => Err(IoError::ParseError(format!(
                "Invalid BITPIX value: {bitpix}"
            ))),
        }
    }

    /// Type announced by `BITPIX` or `ZBITPIX`
    pub(super) fn from_header(header: &FitsHeader, keyword: &str) -> Result<Self> {
        let bitpix = header.get_i64(keyword)?;
        i32::try_from(bitpix)
            .ok()
            .and_then(|bitpix| Self::frombitpix(bitpix).ok())
            .ok_or_else(|| IoError::ParseError(format!("Invalid {keyword} value: {bitpix}")))
    }

    pub(super) fn is_integer(self) -> bool {
        !matches!(self, FitsDataType::Float32 | FitsDataType::Float64)
    }
}

/// A number of either kind, stored or physical
#[derive(Debug, Clone, Copy, PartialEq)]
pub(super) enum Number {
    Integer(i64),
    Real(f64),
}

fn read_stored<R: Read>(reader: &mut R, datatype: FitsDataType) -> Result<Number> {
    let value = match datatype {
        FitsDataType::UInt8 => reader.read_u8().map(|v| Number::Integer(v.into())),
        FitsDataType::Int16 => reader
            .read_i16::<BigEndian>()
            .map(|v| Number::Integer(v.into())),
        FitsDataType::Int32 => reader
            .read_i32::<BigEndian>()
            .map(|v| Number::Integer(v.into())),
        FitsDataType::Int64 => reader.read_i64::<BigEndian>().map(Number::Integer),
        FitsDataType::Float32 => reader
            .read_f32::<BigEndian>()
            .map(|v| Number::Real(v.into())),
        FitsDataType::Float64 => reader.read_f64::<BigEndian>().map(Number::Real),
    };
    value.map_err(|e| IoError::ParseError(format!("Failed to read {datatype:?}: {e}")))
}

/// Trait for numeric types supported by FITS
///
/// It is implemented for `f32`, `f64`, `u8`, `i16`, `u16`, `i32`, `u32` and
/// `i64`. A floating-point type accepts every value, rounded to its precision.
/// An integer type accepts only values that it represents exactly; anything
/// else, including an undefined (blank) pixel, is a conversion error.
pub trait FitsNumeric: Default + Clone {
    /// Read one big-endian value of type `datatype`
    fn read_fits<R: Read>(reader: &mut R, datatype: FitsDataType) -> Result<Self>;
    /// Write the value as a big-endian `datatype`
    ///
    /// For an integer `datatype` the value is rounded to the nearest integer;
    /// a value outside of the range of `datatype` is an error.
    fn write_fits<W: Write>(&self, writer: &mut W, datatype: FitsDataType) -> Result<()>;
}

fn write_integer<W: Write>(value: i64, writer: &mut W, datatype: FitsDataType) -> Result<()> {
    let out_of_range =
        |_| IoError::ConversionError(format!("{value} is out of range for {datatype:?}"));
    match datatype {
        FitsDataType::UInt8 => writer.write_u8(u8::try_from(value).map_err(out_of_range)?),
        FitsDataType::Int16 => {
            writer.write_i16::<BigEndian>(i16::try_from(value).map_err(out_of_range)?)
        }
        FitsDataType::Int32 => {
            writer.write_i32::<BigEndian>(i32::try_from(value).map_err(out_of_range)?)
        }
        FitsDataType::Int64 => writer.write_i64::<BigEndian>(value),
        FitsDataType::Float32 => writer.write_f32::<BigEndian>(value as f32),
        FitsDataType::Float64 => writer.write_f64::<BigEndian>(value as f64),
    }
    .map_err(|e| IoError::FileError(format!("Failed to write {datatype:?}: {e}")))
}

/// The integer with the value of `value`, if there is one in the range of `i64`
fn exact_integer(value: f64) -> Option<i64> {
    const LIMIT: f64 = 9_223_372_036_854_775_808.0;
    (value.fract() == 0.0 && (-LIMIT..LIMIT).contains(&value)).then_some(value as i64)
}

macro_rules! impl_fits_numeric_for_float {
    ($type:ty) => {
        impl FitsNumeric for $type {
            fn read_fits<R: Read>(reader: &mut R, datatype: FitsDataType) -> Result<Self> {
                Ok(match read_stored(reader, datatype)? {
                    Number::Integer(value) => value as $type,
                    Number::Real(value) => value as $type,
                })
            }

            fn write_fits<W: Write>(&self, writer: &mut W, datatype: FitsDataType) -> Result<()> {
                match datatype {
                    FitsDataType::Float32 => writer.write_f32::<BigEndian>(*self as f32),
                    FitsDataType::Float64 => writer.write_f64::<BigEndian>(f64::from(*self)),
                    _ => {
                        let rounded = exact_integer(f64::from(*self).round()).ok_or_else(|| {
                            IoError::ConversionError(format!(
                                "{self} is out of range for {datatype:?}"
                            ))
                        })?;
                        return write_integer(rounded, writer, datatype);
                    }
                }
                .map_err(|e| IoError::FileError(format!("Failed to write {datatype:?}: {e}")))
            }
        }
    };
}

impl_fits_numeric_for_float!(f32);
impl_fits_numeric_for_float!(f64);

macro_rules! impl_fits_numeric_for_integer {
    ($($type:ty),*) => {$(
        impl FitsNumeric for $type {
            fn read_fits<R: Read>(reader: &mut R, datatype: FitsDataType) -> Result<Self> {
                let stored = read_stored(reader, datatype)?;
                match stored {
                    Number::Integer(value) => Some(value),
                    Number::Real(value) => exact_integer(value),
                }
                .and_then(|value| <$type>::try_from(value).ok())
                .ok_or_else(|| {
                    let value = match stored {
                        Number::Integer(value) => value.to_string(),
                        Number::Real(value) => value.to_string(),
                    };
                    IoError::ConversionError(format!(
                        "Value {value} cannot be represented as {}",
                        stringify!($type)
                    ))
                })
            }

            fn write_fits<W: Write>(&self, writer: &mut W, datatype: FitsDataType) -> Result<()> {
                write_integer(i64::from(*self), writer, datatype)
            }
        }
    )*};
}

impl_fits_numeric_for_integer!(u8, i16, u16, i32, u32, i64);

impl Number {
    /// Convert to the type requested by the caller. Going through the
    /// big-endian representation keeps [`FitsNumeric`] the only interface a
    /// foreign implementation of the trait has to provide.
    pub(super) fn convert<T: FitsNumeric>(self) -> Result<T> {
        match self {
            Number::Integer(value) => {
                T::read_fits(&mut value.to_be_bytes().as_slice(), FitsDataType::Int64)
            }
            Number::Real(value) => {
                T::read_fits(&mut value.to_be_bytes().as_slice(), FitsDataType::Float64)
            }
        }
    }
}

/// `physical = zero + scale * stored` (FITS Standard 4.0, equations 3 and 7)
#[derive(Debug, Clone, Copy, PartialEq)]
pub(super) struct Scaling {
    pub(super) scale: f64,
    pub(super) zero: f64,
}

impl Scaling {
    pub(super) fn from_header(header: &FitsHeader, scale: &str, zero: &str) -> Result<Self> {
        Ok(Self {
            scale: header.optional_f64(scale)?.unwrap_or(1.0),
            zero: header.optional_f64(zero)?.unwrap_or(0.0),
        })
    }

    pub(super) fn is_identity(self) -> bool {
        self.scale == 1.0 && self.zero == 0.0
    }

    /// Scale an integer. A mere integer offset, the FITS convention for
    /// unsigned types, is evaluated without rounding.
    pub(super) fn apply_integer(self, stored: i64) -> Number {
        if self.scale == 1.0 && self.zero.fract() == 0.0 && self.zero.abs() <= 2f64.powi(64) {
            let value = i128::from(stored) + self.zero as i128;
            return match i64::try_from(value) {
                Ok(value) => Number::Integer(value),
                Err(_) => Number::Real(value as f64),
            };
        }
        Number::Real(self.apply(stored as f64))
    }

    pub(super) fn apply(self, stored: f64) -> f64 {
        if self.is_identity() {
            stored
        } else {
            self.zero + self.scale * stored
        }
    }
}

/// How the stored pixels of an image turn into physical values
#[derive(Debug, Clone, Copy)]
pub(super) struct PixelTransform {
    pub(super) scaling: Scaling,
    /// Stored integer that marks an undefined pixel
    pub(super) blank: Option<i64>,
}

impl PixelTransform {
    pub(super) fn integer<T: FitsNumeric>(&self, stored: i64) -> Result<T> {
        if self.blank == Some(stored) {
            return Number::Real(f64::NAN).convert();
        }
        self.scaling.apply_integer(stored).convert()
    }

    /// Convert a sequence of big-endian pixels
    pub(super) fn decode<T: FitsNumeric>(
        &self,
        bytes: &[u8],
        datatype: FitsDataType,
    ) -> Result<Vec<T>> {
        let pixels = bytes.chunks_exact(datatype.byte_size());
        if self.scaling.is_identity() && self.blank.is_none() {
            return pixels
                .map(|mut pixel| T::read_fits(&mut pixel, datatype))
                .collect();
        }
        pixels
            .map(|mut pixel| match read_stored(&mut pixel, datatype)? {
                Number::Integer(value) => self.integer(value),
                Number::Real(value) => Number::Real(self.scaling.apply(value)).convert(),
            })
            .collect()
    }
}
