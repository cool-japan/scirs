//! Writing FITS images

use super::header::{CardValue, FitsHeader, HeaderCard, BLOCK_SIZE, CARD_SIZE};
use super::numeric::{FitsDataType, FitsNumeric};
use crate::error::{IoError, Result};
use scirs2_core::ndarray::Array2;
use std::fs::File;
use std::io::{BufWriter, Write};
use std::path::Path;

/// Space for a part of a long string on a `CONTINUE` record, which also has 10
/// characters in front of the string, two quotes and the `&`
const MAX_STRING_PART: usize = CARD_SIZE - 13;

/// FITS file writer
///
/// The first image becomes the primary HDU, every further one an `IMAGE`
/// extension.
pub struct FitsWriter {
    writer: BufWriter<File>,
    currenthdu: usize,
}

impl FitsWriter {
    /// Create a new FITS file
    pub fn create<P: AsRef<Path>>(path: P) -> Result<Self> {
        let file = File::create(path.as_ref())
            .map_err(|e| IoError::FileError(format!("Failed to create file: {e}")))?;

        Ok(Self {
            writer: BufWriter::new(file),
            currenthdu: 0,
        })
    }

    /// Write an HDU with 2D image data
    ///
    /// `data` is indexed `[x, y]` and has the shape `(NAXIS1, NAXIS2)`, exactly
    /// as [`FitsFile::read_image`](super::FitsFile::read_image) returns it. See
    /// [`FitsNumeric::write_fits`] for the conversion to `datatype`.
    pub fn write_image_2d<T: FitsNumeric>(
        &mut self,
        data: &Array2<T>,
        datatype: FitsDataType,
    ) -> Result<()> {
        self.write_image_2d_with_header(data, datatype, &FitsHeader::new())
    }

    /// Write an HDU with 2D image data and additional header cards
    ///
    /// Cards that describe the structure of the file are generated from the
    /// data; those in `header` are skipped, which makes it possible to pass the
    /// header of another image. This includes `BSCALE`, `BZERO` and `BLANK`,
    /// because `data` are physical values and written as such.
    pub fn write_image_2d_with_header<T: FitsNumeric>(
        &mut self,
        data: &Array2<T>,
        datatype: FitsDataType,
        header: &FitsHeader,
    ) -> Result<()> {
        // Everything is encoded before the first byte is written, so that an
        // unsuitable value does not leave half an HDU in the file.
        let (width, height) = data.dim();
        let mut unit = self.encode_header(width, height, datatype, header)?;

        unit.reserve(data.len().saturating_mul(datatype.byte_size()));
        // NAXIS1, the first index, varies fastest.
        for row in data.columns() {
            for value in row {
                value.write_fits(&mut unit, datatype)?;
            }
        }
        unit.resize(unit.len().next_multiple_of(BLOCK_SIZE), 0);

        self.writer
            .write_all(&unit)
            .map_err(|e| IoError::FileError(format!("Failed to write HDU: {e}")))?;
        self.currenthdu += 1;
        Ok(())
    }

    fn encode_header(
        &self,
        width: usize,
        height: usize,
        datatype: FitsDataType,
        additional: &FitsHeader,
    ) -> Result<Vec<u8>> {
        let mut cards = Vec::new();
        let mut add = |keyword: &str, value: CardValue, comment: &str| {
            cards.push(HeaderCard {
                keyword: keyword.to_string(),
                value,
                comment: Some(comment.to_string()),
            });
        };
        let is_primary = self.currenthdu == 0;

        if is_primary {
            add("SIMPLE", CardValue::Boolean(true), "Standard FITS format");
        } else {
            let name = CardValue::String("IMAGE".to_string());
            add("XTENSION", name, "Image extension");
        }
        add(
            "BITPIX",
            CardValue::Integer(datatype.bitpix().into()),
            "Number of bits per pixel",
        );
        add("NAXIS", CardValue::Integer(2), "Number of axes");
        add(
            "NAXIS1",
            CardValue::Integer(width as i64),
            "Length of axis 1",
        );
        add(
            "NAXIS2",
            CardValue::Integer(height as i64),
            "Length of axis 2",
        );
        if is_primary {
            add(
                "EXTEND",
                CardValue::Boolean(true),
                "Extensions are permitted",
            );
        } else {
            add("PCOUNT", CardValue::Integer(0), "No parameters");
            add("GCOUNT", CardValue::Integer(1), "One group");
        }

        let mut bytes = Vec::new();
        for card in &cards {
            encode_card(card, &mut bytes)?;
        }
        for card in additional.cards() {
            if !is_structural(&card.keyword) {
                encode_card(card, &mut bytes)?;
            }
        }
        push_record(&mut bytes, "END");
        bytes.resize(bytes.len().next_multiple_of(BLOCK_SIZE), b' ');
        Ok(bytes)
    }

    /// Flush the writer
    pub fn flush(&mut self) -> Result<()> {
        self.writer
            .flush()
            .map_err(|e| IoError::FileError(format!("Failed to flush: {e}")))
    }

    /// Close the file
    pub fn close(mut self) -> Result<()> {
        self.flush()
    }
}

/// Keywords that describe how the original data were stored
fn is_structural(keyword: &str) -> bool {
    const KEYWORDS: [&str; 17] = [
        "SIMPLE", "XTENSION", "BITPIX", "NAXIS", "EXTEND", "PCOUNT", "GCOUNT", "GROUPS", "TFIELDS",
        "THEAP", "BSCALE", "BZERO", "BLANK", "CHECKSUM", "DATASUM", "DATAMIN", "DATAMAX",
    ];
    // Indexed keywords of images, tables and tile-compressed images
    const PREFIXES: [&str; 18] = [
        "NAXIS", "TFORM", "TTYPE", "TUNIT", "TBCOL", "TSCAL", "TZERO", "TNULL", "TDISP", "TDIM",
        "ZNAXIS", "ZTILE", "ZNAME", "ZVAL", "TDMIN", "TDMAX", "TLMIN", "TLMAX",
    ];
    const COMPRESSION: [&str; 19] = [
        "ZIMAGE", "ZTABLE", "ZCMPTYPE", "ZBITPIX", "ZNAXIS", "ZQUANTIZ", "ZDITHER0", "ZBLANK",
        "ZSCALE", "ZZERO", "ZSIMPLE", "ZEXTEND", "ZTENSION", "ZPCOUNT", "ZGCOUNT", "ZHECKSUM",
        "ZDATASUM", "ZMASKCMP", "ZTHEAP",
    ];
    let keyword = keyword.trim().to_ascii_uppercase();
    KEYWORDS.contains(&keyword.as_str())
        || COMPRESSION.contains(&keyword.as_str())
        || PREFIXES.iter().any(|prefix| {
            keyword.strip_prefix(prefix).is_some_and(|index| {
                !index.is_empty() && index.bytes().all(|byte| byte.is_ascii_digit())
            })
        })
}

/// Append one 80-byte record; `text` consists of ASCII characters
fn push_record(bytes: &mut Vec<u8>, text: &str) {
    let end = bytes.len() + CARD_SIZE;
    bytes.extend(text.bytes().take(CARD_SIZE));
    bytes.resize(end, b' ');
}

/// A header may contain nothing but the ASCII characters 32 to 126.
fn printable(text: &str) -> String {
    text.chars()
        .map(|c| if matches!(c, ' '..='~') { c } else { '?' })
        .collect()
}

fn encode_card(card: &HeaderCard, bytes: &mut Vec<u8>) -> Result<()> {
    let name = printable(card.keyword.trim()).to_ascii_uppercase();
    let comment = card.comment.as_deref().map(printable).unwrap_or_default();

    if matches!(
        name.as_str(),
        "" | "COMMENT" | "HISTORY" | "CONTINUE" | "HIERARCH"
    ) {
        return encode_commentary(&name, &comment, bytes);
    }
    if name == "END" || name.contains('=') {
        return Err(IoError::FileError(format!("Invalid keyword '{name}'")));
    }

    let is_standard = name.len() <= 8
        && name
            .bytes()
            .all(|b| b.is_ascii_uppercase() || b.is_ascii_digit() || b == b'-' || b == b'_');
    let start = if is_standard {
        format!("{name:<8}= ")
    } else {
        format!("HIERARCH {name} = ")
    };

    let value = match &card.value {
        CardValue::String(value) => {
            return encode_string(&start, &printable(value), &comment, bytes)
        }
        CardValue::Boolean(value) => if *value { "T" } else { "F" }.to_string(),
        CardValue::Integer(value) => value.to_string(),
        CardValue::Float(value) => real(*value, &name)?,
        CardValue::Complex(re, im) => format!("({}, {})", real(*re, &name)?, real(*im, &name)?),
        CardValue::None => String::new(),
    };
    let record = if is_standard {
        format!("{start}{value:>20}")
    } else {
        format!("{start}{value}")
    };
    if record.len() > CARD_SIZE {
        return Err(too_long(&name));
    }
    push_with_comment(record, &comment, bytes);
    Ok(())
}

/// Append a record, with as much of the comment as fits
fn push_with_comment(mut record: String, comment: &str, bytes: &mut Vec<u8>) {
    if !comment.is_empty() {
        record.push_str(" / ");
        record.push_str(comment);
    }
    push_record(bytes, &record);
}

fn too_long(keyword: &str) -> IoError {
    IoError::FileError(format!("Card {keyword} does not fit into a header record"))
}

/// Commentary cards have no value; long text is spread over several cards.
fn encode_commentary(name: &str, text: &str, bytes: &mut Vec<u8>) -> Result<()> {
    let mut rest = text;
    loop {
        let (part, tail) = rest.split_at(rest.len().min(CARD_SIZE - 8));
        push_record(bytes, &format!("{name:<8}{part}"));
        if tail.is_empty() {
            return Ok(());
        }
        rest = tail;
    }
}

/// Shortest decimal number that reads back as the same `f64`
fn real(value: f64, keyword: &str) -> Result<String> {
    if !value.is_finite() {
        return Err(IoError::FileError(format!(
            "{keyword} = {value} cannot be stored in a FITS header"
        )));
    }
    let text = format!("{value:?}").to_ascii_uppercase();
    // Without a decimal point it could be taken for an integer.
    Ok(match text.split_once('E') {
        Some((mantissa, exponent)) if !mantissa.contains('.') => format!("{mantissa}.0E{exponent}"),
        _ => text,
    })
}

/// Encode a string; one that is too long for a card uses `CONTINUE` records.
fn encode_string(start: &str, value: &str, comment: &str, bytes: &mut Vec<u8>) -> Result<()> {
    let quoted = value.replace('\'', "''");
    // An `&` at the end of a string would announce a continuation.
    if start.len() + quoted.len() + 2 <= CARD_SIZE && !value.ends_with('&') {
        push_with_comment(format!("{start}'{quoted:<8}'"), comment, bytes);
        return Ok(());
    }

    let mut capacity = (CARD_SIZE - 3)
        .checked_sub(start.len())
        .filter(|&capacity| capacity >= 2)
        .ok_or_else(|| too_long(start.trim_end_matches([' ', '='])))?;
    let mut prefix = start;
    let mut part = String::new();
    for c in value.chars() {
        let width = if c == '\'' { 2 } else { 1 };
        if part.len() + width > capacity {
            push_record(bytes, &format!("{prefix}'{part}&'"));
            prefix = "CONTINUE  ";
            capacity = MAX_STRING_PART;
            part.clear();
        }
        if c == '\'' {
            part.push('\'');
        }
        part.push(c);
    }
    if part.ends_with('&') {
        push_record(bytes, &format!("{prefix}'{part}&'"));
        prefix = "CONTINUE  ";
        part.clear();
    }
    push_with_comment(format!("{prefix}'{part}'"), comment, bytes);
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::super::header::Continuation;
    use super::*;

    /// Encode cards and parse them again
    fn round_trip(cards: Vec<HeaderCard>) -> FitsHeader {
        let mut bytes = Vec::new();
        for card in &cards {
            encode_card(card, &mut bytes).expect("encode");
        }
        assert_eq!(bytes.len() % CARD_SIZE, 0);
        push_record(&mut bytes, "END");
        let mut header = FitsHeader::new();
        assert!(header.parse_block(&bytes, &mut Continuation::default()));
        header
    }

    fn card(keyword: &str, value: CardValue) -> HeaderCard {
        HeaderCard {
            keyword: keyword.to_string(),
            value,
            comment: Some("a / comment".to_string()),
        }
    }

    #[test]
    fn values_survive_a_round_trip() {
        let long = "it's a 'long' string & so on ".repeat(12);
        let long = long.trim_end();
        let values = [
            CardValue::Boolean(false),
            CardValue::Integer(i64::MIN),
            CardValue::Float(0.1 + 0.2),
            CardValue::Float(-1e300),
            CardValue::Float(3.0),
            CardValue::Float(5e-324),
            CardValue::Complex(1.5, -2e-20),
            CardValue::String("O'Neill / x".to_string()),
            CardValue::String("  leading".to_string()),
            CardValue::String(String::new()),
            CardValue::String("ends with &".to_string()),
            CardValue::String("&".repeat(200)),
            CardValue::String("'".repeat(150)),
            CardValue::String("x".repeat(68)),
            CardValue::String("x".repeat(69)),
            CardValue::String(long.to_string()),
            CardValue::None,
        ];
        for keyword in ["KEY", "ESO DET DIT", "LONGKEYWORD"] {
            for value in &values {
                let header = round_trip(vec![card(keyword, value.clone())]);
                assert_eq!(header.cards().len(), 1, "{keyword} {value:?}");
                let read = header.get_card(keyword).expect("card");
                assert_eq!(&read.value, value, "{keyword}");
            }
        }
        let header = round_trip(vec![card("KEY", CardValue::Integer(1))]);
        assert_eq!(header.cards()[0].comment.as_deref(), Some("a / comment"));
    }

    #[test]
    fn unsuitable_cards_are_errors_and_text_is_sanitized() {
        let mut bytes = Vec::new();
        assert!(encode_card(&card("A", CardValue::Float(f64::NAN)), &mut bytes).is_err());
        assert!(encode_card(&card("END", CardValue::None), &mut bytes).is_err());
        assert!(encode_card(&card(&"K ".repeat(40), CardValue::Integer(1)), &mut bytes).is_err());

        let header = round_trip(vec![card("KEY", CardValue::String("é\n日".to_string()))]);
        assert_eq!(header.get_string("KEY").expect("string"), "???");
    }

    #[test]
    fn long_commentary_is_wrapped() {
        let mut history = card("HISTORY", CardValue::None);
        history.comment = Some("0123456789".repeat(10));
        let header = round_trip(vec![history]);
        let text: Vec<_> = header
            .cards()
            .iter()
            .map(|card| card.comment.clone().unwrap_or_default().len())
            .collect();
        assert_eq!(text, [72, 28]);
    }
}
