//! Binary and ASCII tables (FITS Standard 4.0, sections 7.2 and 7.3)

use super::ascii_table::AsciiTable;
use super::header::FitsHeader;
use super::numeric::{Number, Scaling};
use super::reader::{to_usize, HDUType, HDU};
use super::votable::VOTableValue;
use crate::error::{IoError, Result};

/// How often the variable-length arrays of one column may cover the heap.
/// Descriptors may share heap data, but without a limit a small file could
/// describe an arbitrarily large column.
const MAX_HEAP_REUSE: usize = 8;

/// FITS table column reader
pub struct FitsTableReader {
    hdu: HDU,
}

impl FitsTableReader {
    /// Create a new table reader
    pub fn new(hdu: HDU) -> Result<Self> {
        match hdu.hdu_type {
            HDUType::AsciiTable | HDUType::BinaryTable => Ok(Self { hdu }),
            _ => Err(IoError::ParseError("HDU is not a table".to_string())),
        }
    }

    /// Read a column by name
    ///
    /// An exact match is preferred; otherwise the case of the name is ignored,
    /// as the FITS Standard recommends. The result has one value per row:
    ///
    /// | `TFORM` | value |
    /// |---|---|
    /// | `L`, `X` | `Boolean` (`Null` for an undefined `L`) |
    /// | `B`, `I`, `J`, `K`, ASCII `I` | `Integer` |
    /// | `E`, ASCII `E` | `Float` |
    /// | `D`, ASCII `F`, `D` | `Double` |
    /// | `C`, `M` | `Array` of real and imaginary part |
    /// | `A` | `String` without trailing blanks |
    ///
    /// Cells with a repeat count other than 1, and all variable-length cells
    /// (`P`, `Q`), are an `Array` of these; `TDIM` is not applied to them, the
    /// first axis varies fastest. Only strings are split according to `TDIM`
    /// or the `rAw` convention.
    ///
    /// `TSCAL` and `TZERO` have been applied. Integers stay `Integer` when the
    /// scaling is an integer offset (the convention for unsigned types), and
    /// become `Double` otherwise or if they exceed the range of `i64`. Integers
    /// equal to `TNULL` are `Null`.
    pub fn read_column(&self, columnname: &str) -> Result<Vec<VOTableValue>> {
        let names = self.get_columnnames()?;
        let index = names
            .iter()
            .position(|name| name == columnname)
            .or_else(|| {
                names
                    .iter()
                    .position(|name| name.eq_ignore_ascii_case(columnname))
            })
            .ok_or_else(|| IoError::ParseError(format!("Column '{columnname}' not found")))?;

        if self.hdu.hdu_type == HDUType::AsciiTable {
            return AsciiTable::read(&self.hdu)?.column(index);
        }
        if self.hdu.header.get_bool("ZTABLE").unwrap_or(false) {
            return Err(IoError::UnsupportedFormat(
                "Tile-compressed FITS tables (ZTABLE) are not supported".to_string(),
            ));
        }
        BinaryTable::read(&self.hdu)?.column(index)
    }

    /// Get column names
    ///
    /// A column without `TTYPEn` is named `col<n>`.
    pub fn get_columnnames(&self) -> Result<Vec<String>> {
        let header = &self.hdu.header;
        (1..=field_count(header)?)
            .map(|n| {
                let name = header.optional_string(&format!("TTYPE{n}"))?;
                Ok(name.unwrap_or_else(|| format!("col{n}")))
            })
            .collect()
    }

    /// Get number of rows
    pub fn get_row_count(&self) -> Result<usize> {
        to_usize(self.hdu.header.get_size("NAXIS2")?)
    }
}

pub(super) fn field_count(header: &FitsHeader) -> Result<usize> {
    match header.get_size("TFIELDS")? {
        count @ 0..=999 => Ok(count as usize),
        count => Err(IoError::ParseError(format!(
            "TFIELDS = {count} exceeds the limit of 999 columns"
        ))),
    }
}

/// Row length and row count of a table, checked against the data unit
pub(super) fn table_shape(header: &FitsHeader, data_size: usize) -> Result<(usize, usize)> {
    let row_length = to_usize(header.get_size("NAXIS1")?)?;
    let rows = to_usize(header.get_size("NAXIS2")?)?;
    // Rows without bytes are not backed by data, so their number is arbitrary.
    let consistent = header.get_size("NAXIS")? == 2
        && header.get_i64("BITPIX")? == 8
        && (row_length > 0 || rows == 0)
        && row_length
            .checked_mul(rows)
            .is_some_and(|size| size <= data_size);
    if !consistent {
        return Err(IoError::ParseError(format!(
            "Invalid table shape: {rows} rows of {row_length} bytes in {data_size} bytes of data"
        )));
    }
    Ok((row_length, rows))
}

pub(super) fn number_value(number: Number) -> VOTableValue {
    match number {
        Number::Integer(value) => VOTableValue::Integer(value),
        Number::Real(value) => VOTableValue::Double(value),
    }
}

/// Text up to the first NUL, without trailing blanks
fn string_value(bytes: &[u8]) -> VOTableValue {
    let end = bytes.iter().position(|&b| b == 0).unwrap_or(bytes.len());
    let text = String::from_utf8_lossy(&bytes[..end]);
    VOTableValue::String(text.trim_end_matches(' ').to_string())
}

/// Element types of a binary table (FITS Standard 4.0, table 18)
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum ElementType {
    Logical,
    Bit,
    Byte,
    Short,
    Int,
    Long,
    Character,
    Float,
    Double,
    FloatComplex,
    DoubleComplex,
}

impl ElementType {
    fn from_code(code: u8) -> Option<Self> {
        Some(match code {
            b'L' => Self::Logical,
            b'X' => Self::Bit,
            b'B' => Self::Byte,
            b'I' => Self::Short,
            b'J' => Self::Int,
            b'K' => Self::Long,
            b'A' => Self::Character,
            b'E' => Self::Float,
            b'D' => Self::Double,
            b'C' => Self::FloatComplex,
            b'M' => Self::DoubleComplex,
            _ => return None,
        })
    }

    /// Bytes taken by `count` elements
    fn size_of(self, count: usize) -> Option<usize> {
        let size = match self {
            Self::Bit => return Some(count.div_ceil(8)),
            Self::Logical | Self::Byte | Self::Character => 1,
            Self::Short => 2,
            Self::Int | Self::Float => 4,
            Self::Long | Self::Double | Self::FloatComplex => 8,
            Self::DoubleComplex => 16,
        };
        count.checked_mul(size)
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Storage {
    /// `repeat` elements within the row
    Inline { repeat: usize },
    /// Descriptor of an array in the heap, with 64-bit numbers for `Q`
    Heap { present: bool, wide: bool },
}

#[derive(Debug, Clone)]
struct BinaryColumn {
    /// Position within a row
    offset: usize,
    width: usize,
    element: ElementType,
    storage: Storage,
    /// Length of the strings an `A` field is divided into
    substring: Option<usize>,
    scaling: Scaling,
    null: Option<i64>,
}

impl BinaryColumn {
    fn parse(header: &FitsHeader, number: usize, offset: usize) -> Result<Self> {
        let keyword = format!("TFORM{number}");
        let form = header.get_string(&keyword)?;
        let invalid = || IoError::ParseError(format!("Invalid {keyword} value '{form}'"));

        let form_bytes = form.trim().as_bytes();
        let digits = form_bytes.iter().take_while(|b| b.is_ascii_digit()).count();
        let (repeat, rest) = form_bytes.split_at(digits);
        let repeat = match std::str::from_utf8(repeat).map_err(|_| invalid())? {
            "" => 1,
            digits => digits.parse::<usize>().map_err(|_| invalid())?,
        };
        let (&code, suffix) = rest.split_first().ok_or_else(invalid)?;

        let (element, storage, width) = match code {
            b'P' | b'Q' => {
                let element = suffix
                    .first()
                    .and_then(|&code| ElementType::from_code(code))
                    .ok_or_else(invalid)?;
                if repeat > 1 {
                    return Err(invalid());
                }
                let wide = code == b'Q';
                let storage = Storage::Heap {
                    present: repeat == 1,
                    wide,
                };
                (element, storage, repeat * if wide { 16 } else { 8 })
            }
            _ => {
                let element = ElementType::from_code(code).ok_or_else(invalid)?;
                let width = element.size_of(repeat).ok_or_else(invalid)?;
                (element, Storage::Inline { repeat }, width)
            }
        };

        let substring = match (element, storage) {
            (ElementType::Character, Storage::Inline { repeat }) => {
                let from_form = std::str::from_utf8(suffix)
                    .ok()
                    .and_then(|suffix| suffix.parse::<usize>().ok());
                string_length(header, number)?
                    .or(from_form)
                    .filter(|&length| length > 0 && length < repeat)
            }
            _ => None,
        };

        Ok(Self {
            offset,
            width,
            element,
            storage,
            substring,
            scaling: Scaling::from_header(
                header,
                &format!("TSCAL{number}"),
                &format!("TZERO{number}"),
            )?,
            null: match element {
                ElementType::Byte | ElementType::Short | ElementType::Int | ElementType::Long => {
                    header.optional_i64(&format!("TNULL{number}"))?
                }
                _ => None,
            },
        })
    }

    fn integer(&self, stored: i64) -> VOTableValue {
        if self.null == Some(stored) {
            VOTableValue::Null
        } else {
            number_value(self.scaling.apply_integer(stored))
        }
    }

    fn complex(&self, re: f64, im: f64, wrap: fn(f64) -> VOTableValue) -> VOTableValue {
        // TZERO is a real number, it does not affect the imaginary part.
        let im = Scaling {
            zero: 0.0,
            ..self.scaling
        }
        .apply(im);
        VOTableValue::Array(vec![wrap(self.scaling.apply(re)), wrap(im)])
    }

    /// Decode `count` elements; `bytes` has exactly the size they take.
    fn elements(&self, bytes: &[u8], count: usize) -> Vec<VOTableValue> {
        fn each<const N: usize>(
            bytes: &[u8],
            decode: impl Fn([u8; N]) -> VOTableValue,
        ) -> Vec<VOTableValue> {
            bytes.as_chunks().0.iter().map(|&raw| decode(raw)).collect()
        }
        fn single(raw: &[u8]) -> f64 {
            f64::from(f32::from_be_bytes([raw[0], raw[1], raw[2], raw[3]]))
        }
        fn double(raw: &[u8]) -> f64 {
            let mut value = [0; 8];
            value.copy_from_slice(&raw[..8]);
            f64::from_be_bytes(value)
        }

        match self.element {
            ElementType::Logical => each(bytes, |[value]| match value {
                b'T' => VOTableValue::Boolean(true),
                b'F' => VOTableValue::Boolean(false),
                _ => VOTableValue::Null,
            }),
            ElementType::Bit => (0..count)
                .map(|bit| VOTableValue::Boolean(bytes[bit / 8] & (0x80 >> (bit % 8)) != 0))
                .collect(),
            ElementType::Byte => each(bytes, |[value]| self.integer(value.into())),
            ElementType::Short => each(bytes, |raw| self.integer(i16::from_be_bytes(raw).into())),
            ElementType::Int => each(bytes, |raw| self.integer(i32::from_be_bytes(raw).into())),
            ElementType::Long => each(bytes, |raw| self.integer(i64::from_be_bytes(raw))),
            ElementType::Character => each(bytes, |raw: [u8; 1]| string_value(&raw)),
            ElementType::Float => each(bytes, |raw: [u8; 4]| {
                VOTableValue::Float(self.scaling.apply(single(&raw)))
            }),
            ElementType::Double => each(bytes, |raw: [u8; 8]| {
                VOTableValue::Double(self.scaling.apply(double(&raw)))
            }),
            ElementType::FloatComplex => each(bytes, |raw: [u8; 8]| {
                self.complex(single(&raw), single(&raw[4..]), VOTableValue::Float)
            }),
            ElementType::DoubleComplex => each(bytes, |raw: [u8; 16]| {
                self.complex(double(&raw), double(&raw[8..]), VOTableValue::Double)
            }),
        }
    }

    fn inline_value(&self, bytes: &[u8], repeat: usize) -> VOTableValue {
        if self.element == ElementType::Character {
            return match self.substring {
                Some(length) => {
                    VOTableValue::Array(bytes.chunks_exact(length).map(string_value).collect())
                }
                None => string_value(bytes),
            };
        }
        let mut elements = self.elements(bytes, repeat);
        match elements.pop() {
            Some(value) if repeat == 1 => value,
            Some(value) => {
                elements.push(value);
                VOTableValue::Array(elements)
            }
            None => VOTableValue::Array(elements),
        }
    }
}

/// Length of the strings in a character array, i.e. the first axis of `TDIMn`
fn string_length(header: &FitsHeader, number: usize) -> Result<Option<usize>> {
    let dimensions = header.optional_string(&format!("TDIM{number}"))?;
    Ok(dimensions.and_then(|dimensions| {
        let (first, _) = dimensions
            .trim()
            .strip_prefix('(')?
            .strip_suffix(')')?
            .split_once(',')?;
        first.trim().parse().ok()
    }))
}

/// A binary table with its heap
pub(super) struct BinaryTable {
    columns: Vec<BinaryColumn>,
    names: Vec<Option<String>>,
    row_length: usize,
    rows: usize,
    data: Vec<u8>,
    heap_start: usize,
}

impl BinaryTable {
    pub(super) fn read(hdu: &HDU) -> Result<Self> {
        let header = &hdu.header;
        let (row_length, rows) = table_shape(header, hdu.data_size)?;

        let mut columns = Vec::new();
        let mut names = Vec::new();
        let mut offset = 0usize;
        for number in 1..=field_count(header)? {
            let column = BinaryColumn::parse(header, number, offset)?;
            offset = offset
                .checked_add(column.width)
                .filter(|&end| end <= row_length)
                .ok_or_else(|| {
                    IoError::ParseError(format!(
                        "The columns of the table do not fit into NAXIS1 = {row_length} bytes"
                    ))
                })?;
            columns.push(column);
            names.push(header.optional_string(&format!("TTYPE{number}"))?);
        }

        let table_size = row_length * rows;
        let heap_start = match header.optional_size("THEAP")? {
            Some(start) => to_usize(start)?,
            None => table_size,
        };
        if heap_start < table_size || heap_start > hdu.data_size {
            return Err(IoError::ParseError(format!(
                "Invalid heap offset THEAP = {heap_start}"
            )));
        }

        Ok(Self {
            columns,
            names,
            row_length,
            rows,
            data: hdu.read_data()?,
            heap_start,
        })
    }

    pub(super) fn row_count(&self) -> usize {
        self.rows
    }

    /// Index of a column with a reserved name
    pub(super) fn find(&self, name: &str) -> Option<usize> {
        self.names
            .iter()
            .position(|n| n.as_deref().is_some_and(|n| n.eq_ignore_ascii_case(name)))
    }

    fn cell(&self, column: &BinaryColumn, row: usize) -> &[u8] {
        let start = row * self.row_length + column.offset;
        &self.data[start..start + column.width]
    }

    /// Bytes and element count of a variable-length array
    fn heap_array(&self, column: &BinaryColumn, row: usize) -> Result<(&[u8], usize)> {
        let (length, offset) = match column.storage {
            Storage::Heap {
                present: true,
                wide,
            } => {
                let (length, offset) = self.cell(column, row).split_at(column.width / 2);
                if wide {
                    (be_i64(length), be_i64(offset))
                } else {
                    (be_i32(length), be_i32(offset))
                }
            }
            _ => (0, 0),
        };
        if length == 0 {
            return Ok((&[], 0));
        }
        let heap = &self.data[self.heap_start..];
        usize::try_from(length)
            .ok()
            .zip(usize::try_from(offset).ok())
            .and_then(|(length, offset)| {
                let end = offset.checked_add(column.element.size_of(length)?)?;
                Some((heap.get(offset..end)?, length))
            })
            .ok_or_else(|| {
                IoError::ParseError(format!(
                    "Row {}: array of {length} elements at {offset} is outside of the heap",
                    row + 1
                ))
            })
    }

    /// The bytes of all variable-length arrays of a column, or `None` if its
    /// elements are stored within the rows.
    pub(super) fn heap_bytes(&self, index: usize) -> Result<Option<Vec<&[u8]>>> {
        let column = &self.columns[index];
        match column.storage {
            Storage::Inline { .. } => Ok(None),
            Storage::Heap { .. } => self
                .heap_arrays(column)
                .map(|arrays| Some(arrays.into_iter().map(|(bytes, _)| bytes).collect())),
        }
    }

    fn heap_arrays(&self, column: &BinaryColumn) -> Result<Vec<(&[u8], usize)>> {
        let budget = (self.data.len() - self.heap_start).saturating_mul(MAX_HEAP_REUSE);
        let mut used = 0usize;
        (0..self.rows)
            .map(|row| {
                let array = self.heap_array(column, row)?;
                used = used.saturating_add(array.0.len());
                if used > budget {
                    return Err(IoError::ParseError(
                        "The variable-length arrays of a column overlap excessively".to_string(),
                    ));
                }
                Ok(array)
            })
            .collect()
    }

    pub(super) fn column(&self, index: usize) -> Result<Vec<VOTableValue>> {
        let column = &self.columns[index];
        match column.storage {
            Storage::Inline { repeat } => Ok((0..self.rows)
                .map(|row| column.inline_value(self.cell(column, row), repeat))
                .collect()),
            Storage::Heap { .. } => Ok(self
                .heap_arrays(column)?
                .into_iter()
                .map(|(bytes, count)| match column.element {
                    ElementType::Character => string_value(bytes),
                    _ => VOTableValue::Array(column.elements(bytes, count)),
                })
                .collect()),
        }
    }
}

fn be_i32(bytes: &[u8]) -> i64 {
    let mut raw = [0; 4];
    raw.copy_from_slice(bytes);
    i32::from_be_bytes(raw).into()
}

fn be_i64(bytes: &[u8]) -> i64 {
    let mut raw = [0; 8];
    raw.copy_from_slice(bytes);
    i64::from_be_bytes(raw)
}
