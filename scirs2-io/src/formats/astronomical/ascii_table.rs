//! ASCII table extension (FITS Standard 4.0, section 7.2)

use super::header::parse_real;
use super::numeric::Scaling;
use super::reader::HDU;
use super::table::{number_value, table_shape};
use super::votable::VOTableValue;
use crate::error::{IoError, Result};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum FieldType {
    Character,
    Integer,
    /// `F`, `E` or `D` with the number of digits behind an implicit decimal point
    Real {
        decimals: usize,
        single: bool,
    },
}

/// Format and position of one field
#[derive(Debug, Clone)]
struct Field {
    number: usize,
    start: usize,
    width: usize,
    field_type: FieldType,
    scaling: Scaling,
    null: Option<String>,
}

pub(super) struct AsciiTable<'a> {
    hdu: &'a HDU,
    row_length: usize,
    rows: usize,
    data: Vec<u8>,
}

impl<'a> AsciiTable<'a> {
    pub(super) fn read(hdu: &'a HDU) -> Result<Self> {
        let (row_length, rows) = table_shape(&hdu.header, hdu.data_size)?;
        Ok(Self {
            hdu,
            row_length,
            rows,
            data: hdu.read_data()?,
        })
    }

    pub(super) fn column(&self, index: usize) -> Result<Vec<VOTableValue>> {
        let field = self.field(index + 1)?;
        (0..self.rows)
            .map(|row| {
                let start = row * self.row_length + field.start;
                field.value(&self.data[start..start + field.width])
            })
            .collect()
    }

    fn field(&self, number: usize) -> Result<Field> {
        let header = &self.hdu.header;
        let keyword = format!("TFORM{number}");
        let form = header.get_string(&keyword)?;
        let (field_type, width) = parse_format(form.trim())
            .ok_or_else(|| IoError::ParseError(format!("Invalid {keyword} value '{form}'")))?;

        let column = header.get_i64(&format!("TBCOL{number}"))?;
        let start = column
            .checked_sub(1)
            .and_then(|start| usize::try_from(start).ok())
            .filter(|start| {
                start
                    .checked_add(width)
                    .is_some_and(|end| end <= self.row_length)
            })
            .ok_or_else(|| {
                IoError::ParseError(format!(
                    "Column {number} (TBCOL = {column}, {width} characters) is outside of the row"
                ))
            })?;

        Ok(Field {
            number,
            start,
            width,
            field_type,
            scaling: Scaling::from_header(
                header,
                &format!("TSCAL{number}"),
                &format!("TZERO{number}"),
            )?,
            null: header.optional_string(&format!("TNULL{number}"))?,
        })
    }
}

/// Parse `Aw`, `Iw`, `Fw.d`, `Ew.d` or `Dw.d`
fn parse_format(form: &str) -> Option<(FieldType, usize)> {
    let mut chars = form.chars();
    let code = chars.next()?;
    let rest = chars.as_str();
    let (width, decimals) = match rest.split_once('.') {
        Some((width, decimals)) => (width, decimals.parse().ok()?),
        None => (rest, 0),
    };
    // A bare `A` is a single character.
    let width = match width {
        "" if code == 'A' => 1,
        width => width.parse().ok()?,
    };
    let field_type = match code {
        'A' => FieldType::Character,
        'I' => FieldType::Integer,
        'F' | 'D' => FieldType::Real {
            decimals,
            single: false,
        },
        'E' => FieldType::Real {
            decimals,
            single: true,
        },
        _ => return None,
    };
    Some((field_type, width))
}

impl Field {
    fn value(&self, bytes: &[u8]) -> Result<VOTableValue> {
        let text = String::from_utf8_lossy(bytes);
        let text = text.trim_end_matches([' ', '\0']);
        if let Some(null) = &self.null {
            // Blanks around the null string depend on the alignment only.
            if null.trim() == text.trim() {
                return Ok(VOTableValue::Null);
            }
        }

        let number = text.trim_start();
        let invalid = || {
            IoError::ParseError(format!(
                "Invalid number '{number}' in column {}",
                self.number
            ))
        };
        match self.field_type {
            FieldType::Character => Ok(VOTableValue::String(text.to_string())),
            FieldType::Integer => {
                // As in Fortran, a blank numeric field is zero.
                let stored = match number {
                    "" => 0,
                    _ => number.parse().map_err(|_| invalid())?,
                };
                Ok(number_value(self.scaling.apply_integer(stored)))
            }
            FieldType::Real { decimals, single } => {
                let stored = match number {
                    "" => 0.0,
                    _ => parse_fortran_real(number, decimals).ok_or_else(invalid)?,
                };
                let value = self.scaling.apply(stored);
                Ok(if single {
                    VOTableValue::Float(value)
                } else {
                    VOTableValue::Double(value)
                })
            }
        }
    }
}

/// Parse a Fortran real: the letter of a signed exponent may be missing, and
/// without a decimal point the last `decimals` digits are the fraction.
fn parse_fortran_real(text: &str, decimals: usize) -> Option<f64> {
    let split = text
        .char_indices()
        .skip(1)
        .find(|(_, c)| matches!(c, 'E' | 'e' | 'D' | 'd' | '+' | '-'))
        .map_or(text.len(), |(index, _)| index);
    let (mantissa, exponent) = text.split_at(split);
    let exponent: i64 = match exponent.trim_start_matches(['E', 'e', 'D', 'd']) {
        "" if exponent.is_empty() => 0,
        digits => digits.parse().ok()?,
    };
    if mantissa.contains('.') {
        return parse_real(&format!("{mantissa}E{exponent}"));
    }
    let exponent = exponent.checked_sub(i64::try_from(decimals).ok()?)?;
    parse_real(&format!("{mantissa}E{exponent}"))
}
