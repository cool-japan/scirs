//! The Fortran formats of Harwell-Boeing files, such as `(16I5)` or `(1P,5D16.9)`
//!
//! The fields of a line have a fixed width and need no space between them.

use std::io::{BufRead, Write};

use crate::error::{IoError, Result};

/// A format with one repeated edit descriptor
#[derive(Debug, Clone, Copy, PartialEq)]
pub(super) struct Format {
    pub(super) per_line: usize,
    kind: u8,
    width: usize,
    digits: usize,
    /// The `k` of a scale factor `kP`
    scale: i32,
}

fn format_error(message: String) -> IoError {
    IoError::FormatError(message)
}

fn io_error(e: std::io::Error) -> IoError {
    IoError::FileError(e.to_string())
}

/// Splits leading digits (with a sign) from the text.
fn leading_number(text: &str) -> (Option<i32>, &str) {
    let end = text
        .char_indices()
        .find(|(i, c)| !(c.is_ascii_digit() || (*i == 0 && matches!(c, '-' | '+'))))
        .map_or(text.len(), |(i, _)| i);
    (text[..end].parse().ok(), &text[end..])
}

impl Format {
    pub(super) fn integers(per_line: usize, width: usize) -> Self {
        Self {
            per_line,
            kind: b'I',
            width,
            digits: 0,
            scale: 0,
        }
    }

    /// 17 significant digits, which give every `f64` back
    pub(super) fn exact_reals() -> Self {
        Self {
            per_line: 3,
            kind: b'E',
            width: 26,
            digits: 17,
            scale: 0,
        }
    }

    pub(super) fn parse(text: &str) -> Result<Self> {
        let unknown = || format_error(format!("Unsupported Fortran format: {text:?}"));
        let compact: String = text
            .chars()
            .filter(|c| !c.is_whitespace())
            .map(|c| c.to_ascii_uppercase())
            .collect();
        let mut rest = compact
            .strip_prefix('(')
            .and_then(|inner| inner.strip_suffix(')'))
            .ok_or_else(unknown)?;
        let mut scale = 0;
        if let (Some(k), after) = leading_number(rest) {
            if let Some(after) = after.strip_prefix('P') {
                scale = k;
                rest = after.strip_prefix(',').unwrap_or(after);
            }
        }
        let (repeat, mut after) = leading_number(rest);
        // A group such as `5(E16.8)`
        let grouped = after
            .strip_prefix('(')
            .and_then(|inner| inner.strip_suffix(')'));
        if let Some(inner) = grouped {
            after = inner;
        }
        let kind = after.bytes().next().ok_or_else(unknown)?;
        if !b"IEDFG".contains(&kind) {
            return Err(unknown());
        }
        let (width, after) = leading_number(&after[1..]);
        let (digits, after) = match after.strip_prefix('.') {
            Some(after) => leading_number(after),
            None => (Some(0), after),
        };
        // The width of the exponent, as in `E25.16E3`, does not matter to a reader.
        let after = match after.strip_prefix('E') {
            Some(exponent) => leading_number(exponent).1,
            None => after,
        };
        let size = |x: Option<i32>| x.and_then(|x| usize::try_from(x).ok());
        match (size(repeat.or(Some(1))), size(width), size(digits)) {
            (Some(per_line), Some(width), Some(digits))
                if per_line > 0 && width > 0 && after.is_empty() =>
            {
                Ok(Self {
                    per_line,
                    kind,
                    width,
                    digits,
                    scale,
                })
            }
            _ => Err(unknown()),
        }
    }

    pub(super) fn is_integer(self) -> bool {
        self.kind == b'I'
    }

    pub(super) fn width(self) -> usize {
        self.width
    }

    pub(super) fn lines(self, count: usize) -> usize {
        count.div_ceil(self.per_line)
    }

    /// Reads `count` fields from as many lines as they take.
    pub(super) fn read<R: BufRead, T>(
        self,
        reader: &mut R,
        count: usize,
        parse: impl Fn(&str) -> Option<T>,
    ) -> Result<Vec<T>> {
        // The count is from the file, which can be wrong.
        let mut values = Vec::with_capacity(count.min(1 << 20));
        let mut line = String::new();
        while values.len() < count {
            line.clear();
            if reader.read_line(&mut line).map_err(io_error)? == 0 {
                return Err(format_error(format!(
                    "Expected {count} numbers, got {} before the end of the file",
                    values.len()
                )));
            }
            let text = line.trim_end();
            let wanted = self.per_line.min(count - values.len());
            let fixed = (0..wanted).map(|field| {
                let start = field * self.width;
                let end = (start + self.width).min(text.len());
                text.get(start..end)
                    .and_then(|field| parse(field.trim()))
                    .ok_or(field)
            });
            match fixed.collect::<std::result::Result<Vec<T>, usize>>() {
                Ok(fields) => values.extend(fields),
                // SciPy states a width of one more than it writes.
                Err(field) => {
                    let words: Option<Vec<T>> = text.split_whitespace().map(&parse).collect();
                    let words = words.filter(|words| words.len() == wanted).ok_or_else(|| {
                        format_error(format!("Field {} is no number in {text:?}", field + 1))
                    })?;
                    values.extend(words);
                }
            }
        }
        Ok(values)
    }

    /// The value of a field of a real number, for which Fortran needs neither a point nor the
    /// letter of an exponent
    pub(super) fn parse_real(self, field: &str) -> Option<f64> {
        let field = field.to_ascii_uppercase().replace('D', "E");
        let exponent = field.find('E').or_else(|| {
            let sign = field.rfind(['+', '-']).filter(|&i| i > 0)?;
            field[..sign]
                .ends_with(|c: char| c.is_ascii_digit() || c == '.')
                .then_some(sign)
        });
        let (mantissa, power) = match exponent {
            Some(i) => (
                &field[..i],
                field[i..].trim_start_matches('E').parse::<i32>().ok()?,
            ),
            // The scale factor is only for numbers without an exponent.
            None => (field.as_str(), -self.scale),
        };
        let implied = if mantissa.contains('.') {
            0
        } else {
            i32::try_from(self.digits).ok()?
        };
        // Together, so that the result is rounded only once
        match mantissa.parse::<f64>() {
            Ok(value) if !value.is_finite() => Some(value),
            _ => format!("{mantissa}E{}", power.checked_sub(implied)?)
                .parse()
                .ok(),
        }
    }

    fn write<W: Write>(
        self,
        writer: &mut W,
        fields: impl Iterator<Item = Result<String>>,
    ) -> Result<()> {
        let mut column = 0;
        for field in fields {
            let field = field?;
            if field.len() > self.width {
                return Err(format_error(format!(
                    "{field} needs more than {} characters",
                    self.width
                )));
            }
            if column == self.per_line {
                writeln!(writer).map_err(io_error)?;
                column = 0;
            }
            write!(writer, "{field:>width$}", width = self.width).map_err(io_error)?;
            column += 1;
        }
        if column > 0 {
            writeln!(writer).map_err(io_error)?;
        }
        Ok(())
    }

    pub(super) fn write_integers<W: Write>(self, writer: &mut W, data: &[usize]) -> Result<()> {
        // Files count from one.
        self.write(writer, data.iter().map(|x| Ok((x + 1).to_string())))
    }

    pub(super) fn write_reals<W: Write>(self, writer: &mut W, data: &[f64]) -> Result<()> {
        self.write(writer, data.iter().map(|&x| self.real(x)))
    }

    fn real(self, x: f64) -> Result<String> {
        if !x.is_finite() {
            return Ok(x.to_string());
        }
        if self.kind == b'F' {
            let scaled = x * 10.0_f64.powi(self.scale);
            return Ok(format!("{scaled:.digits$}", digits = self.digits));
        }
        // `0.123E+01`, or `1.23E+00` with the scale factor one
        let whole = usize::from(self.scale == 1);
        let significant = self.digits + whole;
        if significant == 0 {
            return Err(format_error(format!("{self:?} has no digits")));
        }
        let text = format!("{x:.decimals$e}", decimals = significant - 1);
        let (mantissa, exponent) = text
            .split_once('e')
            .ok_or_else(|| format_error(format!("{x} has no exponent")))?;
        let exponent: i32 = exponent
            .parse()
            .map_err(|_| format_error(format!("{x} has no exponent")))?;
        let exponent = if x == 0.0 {
            0
        } else {
            exponent + 1 - whole as i32
        };
        let sign = if mantissa.starts_with('-') { "-" } else { "" };
        let digits: String = mantissa.chars().filter(char::is_ascii_digit).collect();
        let (before, after) = digits.split_at(whole);
        let before = if whole == 0 { "0" } else { before };
        // Fortran leaves out the letter for an exponent of three digits.
        let letter = match (exponent.abs() > 99, self.kind) {
            (true, _) => "",
            (_, b'D') => "D",
            _ => "E",
        };
        Ok(format!("{sign}{before}.{after}{letter}{exponent:+03}"))
    }
}

impl std::fmt::Display for Format {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        let scale = match self.scale {
            0 => String::new(),
            k => format!("{k}P,"),
        };
        write!(
            f,
            "({scale}{}{}{}",
            self.per_line,
            char::from(self.kind),
            self.width
        )?;
        if self.kind != b'I' {
            write!(f, ".{}", self.digits)?;
        }
        write!(f, ")")
    }
}
