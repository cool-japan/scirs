//! FITS header units: cards, keyword lookup and parsing (FITS Standard 4.0, section 4)

use super::source::DataSource;
use crate::error::{IoError, Result};
use std::collections::HashMap;
use std::sync::Arc;

/// Length of a header card in bytes
pub(super) const CARD_SIZE: usize = 80;
/// Length of a logical FITS block in bytes
pub(super) const BLOCK_SIZE: usize = 2880;

/// Prefix of the ESO convention for keywords that do not fit into 8 characters
const HIERARCH: &str = "HIERARCH";

/// FITS header
#[derive(Debug, Clone)]
pub struct FitsHeader {
    /// Header cards (key-value pairs)
    cards: Vec<HeaderCard>,
    /// Quick lookup map
    card_map: HashMap<String, usize>,
    /// The file the header was read from. It travels with the header so that an
    /// [`HDU`](super::HDU), whose fields are all public, can still find its data.
    origin: Option<Arc<DataSource>>,
}

/// Header card
///
/// A card is the logical unit: a string continued over several physical
/// 80-character records with the `CONTINUE` convention is one `HeaderCard`.
#[derive(Debug, Clone)]
pub struct HeaderCard {
    /// Keyword (up to 8 characters; longer for `HIERARCH` keywords, which are
    /// stored without the `HIERARCH` prefix, e.g. `ESO DET DIT`)
    pub keyword: String,
    /// Value
    pub value: CardValue,
    /// Comment
    pub comment: Option<String>,
}

/// FITS header card values
#[derive(Debug, Clone, PartialEq)]
pub enum CardValue {
    /// Boolean value
    Boolean(bool),
    /// Integer value
    Integer(i64),
    /// Floating point value
    Float(f64),
    /// String value
    String(String),
    /// Complex value
    Complex(f64, f64),
    /// No value (commentary card, or a keyword whose value is undefined)
    None,
}

impl FitsHeader {
    /// Create a new empty header
    pub fn new() -> Self {
        Self {
            cards: Vec::new(),
            card_map: HashMap::new(),
            origin: None,
        }
    }

    /// Add a card to the header
    ///
    /// If a keyword occurs more than once, lookups return the card added last.
    pub fn add_card(&mut self, card: HeaderCard) {
        let index = self.cards.len();
        self.card_map.insert(lookup_key(&card.keyword), index);
        self.cards.push(card);
    }

    /// Get a card by keyword
    ///
    /// Keywords are case-insensitive. A `HIERARCH` keyword is found with and
    /// without its prefix (`HIERARCH ESO DET DIT` or `ESO DET DIT`).
    pub fn get_card(&self, keyword: &str) -> Option<&HeaderCard> {
        self.card_map
            .get(&lookup_key(keyword))
            .and_then(|&index| self.cards.get(index))
    }

    /// Get a boolean value
    pub fn get_bool(&self, keyword: &str) -> Result<bool> {
        match self.require(keyword)? {
            CardValue::Boolean(b) => Ok(*b),
            _ => Err(wrong_type(keyword, "a boolean")),
        }
    }

    /// Get an integer value
    pub fn get_i64(&self, keyword: &str) -> Result<i64> {
        match self.require(keyword)? {
            CardValue::Integer(i) => Ok(*i),
            _ => Err(wrong_type(keyword, "an integer")),
        }
    }

    /// Get a float value
    pub fn get_f64(&self, keyword: &str) -> Result<f64> {
        match self.require(keyword)? {
            CardValue::Float(f) => Ok(*f),
            CardValue::Integer(i) => Ok(*i as f64),
            _ => Err(wrong_type(keyword, "a number")),
        }
    }

    /// Get a string value
    pub fn get_string(&self, keyword: &str) -> Result<String> {
        match self.require(keyword)? {
            CardValue::String(s) => Ok(s.clone()),
            _ => Err(wrong_type(keyword, "a string")),
        }
    }

    /// Get all cards
    pub fn cards(&self) -> &[HeaderCard] {
        &self.cards
    }

    /// Check if a keyword exists
    pub fn has_keyword(&self, keyword: &str) -> bool {
        self.card_map.contains_key(&lookup_key(keyword))
    }

    fn require(&self, keyword: &str) -> Result<&CardValue> {
        self.get_card(keyword)
            .map(|card| &card.value)
            .ok_or_else(|| IoError::ParseError(format!("Keyword {keyword} not found")))
    }

    /// Whether the keyword is present with a value; a card with an undefined
    /// value counts as absent.
    fn is_defined(&self, keyword: &str) -> bool {
        self.get_card(keyword)
            .is_some_and(|card| card.value != CardValue::None)
    }

    /// Integer keyword that may be absent; a value of another type is an error.
    pub(super) fn optional_i64(&self, keyword: &str) -> Result<Option<i64>> {
        self.is_defined(keyword)
            .then(|| self.get_i64(keyword))
            .transpose()
    }

    /// Numeric keyword that may be absent; a value of another type is an error.
    pub(super) fn optional_f64(&self, keyword: &str) -> Result<Option<f64>> {
        self.is_defined(keyword)
            .then(|| self.get_f64(keyword))
            .transpose()
    }

    /// String keyword that may be absent; a value of another type is an error.
    pub(super) fn optional_string(&self, keyword: &str) -> Result<Option<String>> {
        self.is_defined(keyword)
            .then(|| self.get_string(keyword))
            .transpose()
    }

    /// Mandatory keyword that holds a size or a count
    pub(super) fn get_size(&self, keyword: &str) -> Result<u64> {
        to_size(keyword, self.get_i64(keyword)?)
    }

    /// Optional keyword that holds a size or a count
    pub(super) fn optional_size(&self, keyword: &str) -> Result<Option<u64>> {
        self.optional_i64(keyword)?
            .map(|value| to_size(keyword, value))
            .transpose()
    }

    /// Axis lengths `<prefix>1 ..= <prefix>n`, with n taken from `<prefix>`
    /// (`NAXIS`, or `ZNAXIS` for tile-compressed images)
    pub(super) fn axis_lengths(&self, prefix: &str) -> Result<Vec<u64>> {
        let count = self.get_size(prefix)?;
        if count > 999 {
            return Err(IoError::ParseError(format!(
                "{prefix} = {count} exceeds the limit of 999 axes"
            )));
        }
        (1..=count)
            .map(|axis| self.get_size(&format!("{prefix}{axis}")))
            .collect()
    }

    pub(super) fn set_origin(&mut self, source: Arc<DataSource>) {
        self.origin = Some(source);
    }

    pub(super) fn origin(&self) -> Result<&DataSource> {
        self.origin.as_deref().ok_or_else(|| {
            IoError::NotFound("The header does not belong to a FITS file on disk".to_string())
        })
    }

    /// Parse one 2880-byte header block. Returns `true` once `END` was found.
    pub(super) fn parse_block(&mut self, block: &[u8], pending: &mut Continuation) -> bool {
        for card in block.as_chunks::<CARD_SIZE>().0 {
            if &card[..8] == b"END     " {
                self.finish_continuation(pending);
                return true;
            }
            self.parse_card(card, pending);
        }
        false
    }

    fn parse_card(&mut self, bytes: &[u8], pending: &mut Continuation) {
        let keyword = text(&bytes[..8]);

        if keyword == "CONTINUE" && pending.active {
            if let Some((part, comment)) = parse_quoted(&bytes[8..]) {
                pending.append(part, comment);
                return;
            }
        }
        self.finish_continuation(pending);

        let card = match split_value(&keyword, bytes) {
            Some((keyword, field)) => {
                let (value, comment) = parse_value(field);
                HeaderCard {
                    keyword,
                    value,
                    comment,
                }
            }
            None => HeaderCard {
                keyword,
                value: CardValue::None,
                comment: Some(text(&bytes[8..])),
            },
        };

        pending.active = matches!(&card.value, CardValue::String(s) if s.ends_with('&'));
        self.add_card(card);
    }

    /// Merge the collected `CONTINUE` records into the card they belong to
    fn finish_continuation(&mut self, pending: &mut Continuation) {
        if pending.records > 0 {
            if let Some(card) = self.cards.last_mut() {
                if let CardValue::String(value) = &mut card.value {
                    value.pop();
                    value.push_str(&pending.value);
                    value.truncate(value.trim_end_matches(' ').len());
                }
                if !pending.comment.is_empty() {
                    let comment = card.comment.get_or_insert_with(String::new);
                    if !comment.is_empty() {
                        comment.push(' ');
                    }
                    comment.push_str(&pending.comment);
                }
            }
        }
        *pending = Continuation::default();
    }
}

impl Default for FitsHeader {
    fn default() -> Self {
        Self::new()
    }
}

/// State of a long string that is spread over `CONTINUE` records
/// (FITS Standard 4.0, section 4.2.1.2)
#[derive(Debug, Default)]
pub(super) struct Continuation {
    /// The previous record holds a string that ends with `&`
    active: bool,
    records: usize,
    value: String,
    comment: String,
}

impl Continuation {
    fn append(&mut self, part: String, comment: Option<String>) {
        if self.records > 0 {
            self.value.pop();
        }
        self.active = part.ends_with('&');
        self.records += 1;
        // An `&` on the last record continues nothing and belongs to the value;
        // it is only removed when the next record arrives.
        self.value.push_str(&part);
        if let Some(comment) = comment.filter(|c| !c.is_empty()) {
            if !self.comment.is_empty() {
                self.comment.push(' ');
            }
            self.comment.push_str(&comment);
        }
    }
}

fn to_size(keyword: &str, value: i64) -> Result<u64> {
    u64::try_from(value)
        .map_err(|_| IoError::ParseError(format!("{keyword} = {value} must not be negative")))
}

fn wrong_type(keyword: &str, expected: &str) -> IoError {
    IoError::ParseError(format!("Keyword {keyword} is not {expected}"))
}

fn lookup_key(keyword: &str) -> String {
    let key = keyword.trim().to_ascii_uppercase();
    match key.strip_prefix(HIERARCH) {
        Some(rest) if rest.starts_with(' ') => rest.trim_start().to_string(),
        _ => key,
    }
}

/// Text of a card field. Trailing blanks carry no information in FITS.
fn text(bytes: &[u8]) -> String {
    String::from_utf8_lossy(bytes)
        .trim_end_matches([' ', '\0'])
        .to_string()
}

/// Separate keyword and value field; `None` for commentary cards
fn split_value<'a>(keyword: &str, bytes: &'a [u8]) -> Option<(String, &'a [u8])> {
    match keyword {
        "" | "COMMENT" | "HISTORY" | "CONTINUE" => None,
        HIERARCH => {
            let equals = bytes.iter().position(|&b| b == b'=')?;
            let name = text(&bytes[8..equals]).trim_start().to_ascii_uppercase();
            (!name.is_empty()).then(|| (name, &bytes[equals + 1..]))
        }
        _ => (bytes[8] == b'=').then(|| (keyword.to_string(), &bytes[9..])),
    }
}

/// Parse the value field of a card, i.e. everything after `=`
fn parse_value(field: &[u8]) -> (CardValue, Option<String>) {
    if let Some((value, comment)) = parse_quoted(field) {
        return (CardValue::String(value), comment);
    }
    let (value, comment) = match field.iter().position(|&b| b == b'/') {
        Some(slash) => (&field[..slash], Some(comment_text(&field[slash + 1..]))),
        None => (field, None),
    };
    (parse_scalar(text(value).trim()), comment)
}

fn comment_text(bytes: &[u8]) -> String {
    let comment = text(bytes);
    comment.strip_prefix(' ').unwrap_or(&comment).to_string()
}

/// Parse a quoted string and the comment behind it. Within the string a quote
/// is written as two quotes, and leading blanks are significant.
fn parse_quoted(field: &[u8]) -> Option<(String, Option<String>)> {
    let start = field.iter().position(|&b| b != b' ')?;
    if field[start] != b'\'' {
        return None;
    }
    let mut value = Vec::new();
    let mut index = start + 1;
    while let Some(&byte) = field.get(index) {
        index += 1;
        if byte == b'\'' {
            if field.get(index) != Some(&b'\'') {
                break;
            }
            index += 1;
        }
        value.push(byte);
    }
    let rest = &field[index..];
    let comment = rest
        .iter()
        .position(|&b| b == b'/')
        .map(|slash| comment_text(&rest[slash + 1..]));
    Some((text(&value), comment))
}

fn parse_scalar(value: &str) -> CardValue {
    match value {
        "" => return CardValue::None,
        "T" => return CardValue::Boolean(true),
        "F" => return CardValue::Boolean(false),
        _ => {}
    }
    if let Ok(integer) = value.parse::<i64>() {
        return CardValue::Integer(integer);
    }
    if let Some(float) = parse_real(value) {
        return CardValue::Float(float);
    }
    let parts = value
        .strip_prefix('(')
        .and_then(|v| v.strip_suffix(')'))
        .and_then(|v| v.split_once(','));
    if let Some((re, im)) = parts {
        if let (Some(re), Some(im)) = (parse_real(re.trim()), parse_real(im.trim())) {
            return CardValue::Complex(re, im);
        }
    }
    CardValue::String(value.to_string())
}

/// Parse a FITS real number, whose exponent letter may be `E` or `D`
pub(super) fn parse_real(value: &str) -> Option<f64> {
    // `str::parse` also accepts `inf` and `nan`, which are not FITS numbers.
    let is_number = value
        .bytes()
        .all(|b| b.is_ascii_digit() || matches!(b, b'+' | b'-' | b'.' | b'E' | b'e' | b'D' | b'd'));
    if !is_number {
        return None;
    }
    value.replace(['D', 'd'], "E").parse().ok()
}
