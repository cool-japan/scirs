//! VOTable (Virtual Observatory Table) support

use crate::error::{IoError, Result};
use std::collections::HashMap;
use std::path::Path;

/// VOTable (Virtual Observatory Table) support
pub struct VOTable {
    /// Table metadata
    pub metadata: HashMap<String, String>,
    /// Column definitions
    pub columns: Vec<VOTableColumn>,
    /// Table data
    pub data: Vec<Vec<VOTableValue>>,
}

/// VOTable column definition
#[derive(Debug, Clone)]
pub struct VOTableColumn {
    /// Column name
    pub name: String,
    /// Data type
    pub datatype: String,
    /// Array size (for array columns)
    pub arraysize: Option<String>,
    /// Unit
    pub unit: Option<String>,
    /// Description
    pub description: Option<String>,
    /// UCD (Unified Content Descriptor)
    pub ucd: Option<String>,
}

/// VOTable value types
#[derive(Debug, Clone, PartialEq)]
pub enum VOTableValue {
    /// Boolean value
    Boolean(bool),
    /// Integer value
    Integer(i64),
    /// Float value
    Float(f64),
    /// Double value
    Double(f64),
    /// String value
    String(String),
    /// Array of values
    Array(Vec<VOTableValue>),
    /// Null value
    Null,
}

impl VOTable {
    /// Create a new empty VOTable
    pub fn new() -> Self {
        Self {
            metadata: HashMap::new(),
            columns: Vec::new(),
            data: Vec::new(),
        }
    }

    /// Add a column definition
    pub fn add_column(&mut self, column: VOTableColumn) {
        self.columns.push(column);
    }

    /// Add a row of data
    pub fn add_row(&mut self, row: Vec<VOTableValue>) -> Result<()> {
        if row.len() != self.columns.len() {
            return Err(IoError::FileError(format!(
                "Row has {} values but table has {} columns",
                row.len(),
                self.columns.len()
            )));
        }
        self.data.push(row);
        Ok(())
    }

    /// Get column by name
    pub fn get_column(&self, name: &str) -> Option<usize> {
        self.columns.iter().position(|c| c.name == name)
    }

    /// Get column data
    pub fn get_column_data(&self, columnindex: usize) -> Result<Vec<&VOTableValue>> {
        if columnindex >= self.columns.len() {
            return Err(IoError::ParseError(format!(
                "Column _index {columnindex} out of range"
            )));
        }

        Ok(self.data.iter().map(|row| &row[columnindex]).collect())
    }

    /// Read the first table of a VOTable file
    ///
    /// `INFO` and `PARAM` elements in front of the table data become `metadata`.
    /// The cells get the type of their column: an array if `arraysize` is given
    /// (but a string for the character types), and `Null` if they are empty or equal
    /// to the null value of the column. Tables that are not serialized as
    /// `TABLEDATA` are an error.
    pub fn read<P: AsRef<Path>>(path: P) -> Result<Self> {
        let path = path.as_ref();
        let content =
            std::fs::read(path).map_err(|_| IoError::FileNotFound(path.display().to_string()))?;
        Self::parse(&String::from_utf8_lossy(&content))
    }

    fn parse(content: &str) -> Result<Self> {
        let mut table = Self::new();
        let mut nulls: Vec<Option<String>> = Vec::new();
        let mut row: Option<Vec<VOTableValue>> = None;
        let mut text = String::new();
        let (mut is_votable, mut in_table, mut in_field) = (false, false, false);

        let mut parser = XmlParser {
            rest: content,
            open_empty: None,
        };
        while let Some(event) = parser.next_event()? {
            match event {
                XmlEvent::Text(part) => text.push_str(&part),
                XmlEvent::Start(tag) => {
                    text.clear();
                    match tag.name {
                        "VOTABLE" => is_votable = true,
                        _ if !is_votable => break,
                        "TABLE" => in_table = true,
                        "INFO" | "PARAM" => {
                            if let (Some(name), Some(value)) = (tag.get("name"), tag.get("value")) {
                                table.metadata.insert(name, value);
                            }
                        }
                        "FIELD" if in_table => {
                            in_field = true;
                            nulls.push(None);
                            table.add_column(VOTableColumn {
                                name: tag.get("name").unwrap_or_default(),
                                datatype: tag.get("datatype").ok_or_else(|| {
                                    IoError::ParseError("FIELD without datatype".to_string())
                                })?,
                                arraysize: tag.get("arraysize"),
                                unit: tag.get("unit"),
                                description: None,
                                ucd: tag.get("ucd"),
                            });
                        }
                        "VALUES" if in_field => {
                            if let Some(null) = nulls.last_mut() {
                                *null = tag.get("null");
                            }
                        }
                        "BINARY" | "BINARY2" | "FITS" | "PARQUET" if in_table => {
                            return Err(IoError::UnsupportedFormat(format!(
                                "VOTable serialization {}",
                                tag.name
                            )));
                        }
                        "TR" if in_table => row = Some(Vec::new()),
                        _ => {}
                    }
                }
                XmlEvent::End(name) => {
                    match name {
                        "TABLE" | "VOTABLE" => return Ok(table),
                        "FIELD" => in_field = false,
                        "DESCRIPTION" if in_field => {
                            if let Some(column) = table.columns.last_mut() {
                                column.description = Some(text.trim().to_string());
                            }
                        }
                        "TD" => {
                            if let Some(row) = &mut row {
                                let index = row.len();
                                let column = table.columns.get(index).ok_or_else(|| {
                                    IoError::ParseError(
                                        "VOTable row with more cells than fields".to_string(),
                                    )
                                })?;
                                row.push(column.parse_cell(&text, nulls[index].as_deref())?);
                            }
                        }
                        "TR" => {
                            if let Some(row) = row.take() {
                                table.add_row(row)?;
                            }
                        }
                        _ => {}
                    }
                    text.clear();
                }
            }
        }
        Err(IoError::ParseError(if is_votable {
            "The VOTable file ends prematurely".to_string()
        } else {
            "Not a VOTable file".to_string()
        }))
    }

    /// Write VOTable to XML file, with the data serialized as `TABLEDATA`
    pub fn write<P: AsRef<Path>>(&self, path: P) -> Result<()> {
        std::fs::write(path.as_ref(), self.to_xml())
            .map_err(|e| IoError::FileError(format!("Failed to write VOTable: {e}")))
    }

    fn to_xml(&self) -> String {
        let mut xml = String::from(concat!(
            "<?xml version=\"1.0\" encoding=\"UTF-8\"?>\n",
            "<VOTABLE version=\"1.4\" xmlns=\"http://www.ivoa.net/xml/VOTable/v1.3\">\n",
            "  <RESOURCE>\n"
        ));
        let mut metadata: Vec<_> = self.metadata.iter().collect();
        metadata.sort();
        for (name, value) in metadata {
            xml.push_str(&format!(
                "    <INFO name=\"{}\" value=\"{}\"/>\n",
                escape(name),
                escape(value)
            ));
        }

        xml.push_str("    <TABLE>\n");
        for column in &self.columns {
            xml.push_str("      <FIELD");
            for (attribute, value) in [
                ("name", Some(&column.name)),
                ("datatype", Some(&column.datatype)),
                ("arraysize", column.arraysize.as_ref()),
                ("unit", column.unit.as_ref()),
                ("ucd", column.ucd.as_ref()),
            ] {
                if let Some(value) = value {
                    xml.push_str(&format!(" {attribute}=\"{}\"", escape(value)));
                }
            }
            match &column.description {
                Some(description) => xml.push_str(&format!(
                    "><DESCRIPTION>{}</DESCRIPTION></FIELD>\n",
                    escape(description)
                )),
                None => xml.push_str("/>\n"),
            }
        }

        xml.push_str("      <DATA>\n        <TABLEDATA>\n");
        for row in &self.data {
            xml.push_str("          <TR>");
            for value in row {
                match value {
                    VOTableValue::Null => xml.push_str("<TD/>"),
                    value => xml.push_str(&format!("<TD>{}</TD>", escape(&cell_text(value)))),
                }
            }
            xml.push_str("</TR>\n");
        }
        xml.push_str(concat!(
            "        </TABLEDATA>\n      </DATA>\n    </TABLE>\n",
            "  </RESOURCE>\n</VOTABLE>\n"
        ));
        xml
    }
}

impl VOTableColumn {
    fn parse_cell(&self, text: &str, null: Option<&str>) -> Result<VOTableValue> {
        let trimmed = text.trim();
        if trimmed.is_empty() || null.is_some_and(|null| null.trim() == trimmed) {
            return Ok(VOTableValue::Null);
        }
        if matches!(self.datatype.as_str(), "char" | "unicodeChar") {
            return Ok(VOTableValue::String(text.to_string()));
        }
        let is_complex = matches!(self.datatype.as_str(), "floatComplex" | "doubleComplex");
        let is_scalar = matches!(self.arraysize.as_deref(), None | Some("" | "1"));
        if is_scalar && !is_complex {
            return self.parse_element(trimmed);
        }
        trimmed
            .split_whitespace()
            .map(|element| self.parse_element(element))
            .collect::<Result<_>>()
            .map(VOTableValue::Array)
    }

    fn parse_element(&self, text: &str) -> Result<VOTableValue> {
        let value = match self.datatype.as_str() {
            "boolean" | "bit" => match text {
                "1" | "T" | "t" | "TRUE" | "true" | "True" => Some(VOTableValue::Boolean(true)),
                "0" | "F" | "f" | "FALSE" | "false" | "False" => Some(VOTableValue::Boolean(false)),
                "?" => Some(VOTableValue::Null),
                _ => None,
            },
            "unsignedByte" | "short" | "int" | "long" => match text.strip_prefix("0x") {
                Some(digits) => i64::from_str_radix(digits, 16).ok(),
                None => text.parse().ok(),
            }
            .map(VOTableValue::Integer),
            "float" | "floatComplex" => text.parse().ok().map(VOTableValue::Float),
            "double" | "doubleComplex" => text.parse().ok().map(VOTableValue::Double),
            other => {
                return Err(IoError::UnsupportedFormat(format!(
                    "VOTable datatype '{other}'"
                )))
            }
        };
        value.ok_or_else(|| {
            IoError::ParseError(format!(
                "Invalid {} value '{text}' in column '{}'",
                self.datatype, self.name
            ))
        })
    }
}

/// Text of a cell; the elements of an array are separated by blanks.
fn cell_text(value: &VOTableValue) -> String {
    match value {
        VOTableValue::String(s) => s.clone(),
        VOTableValue::Integer(i) => i.to_string(),
        VOTableValue::Float(f) | VOTableValue::Double(f) if f.is_infinite() => {
            if *f > 0.0 { "+Inf" } else { "-Inf" }.to_string()
        }
        VOTableValue::Float(f) | VOTableValue::Double(f) => format!("{f:?}"),
        VOTableValue::Boolean(b) => b.to_string(),
        VOTableValue::Null => "?".to_string(),
        VOTableValue::Array(values) => values.iter().map(cell_text).collect::<Vec<_>>().join(" "),
    }
}

fn escape(text: &str) -> String {
    let mut escaped = String::with_capacity(text.len());
    for c in text.chars() {
        match c {
            '&' => escaped.push_str("&amp;"),
            '<' => escaped.push_str("&lt;"),
            '>' => escaped.push_str("&gt;"),
            '"' => escaped.push_str("&quot;"),
            // XML parsers replace these within attributes.
            '\n' | '\r' | '\t' => escaped.push_str(&format!("&#{};", u32::from(c))),
            c => escaped.push(c),
        }
    }
    escaped
}

fn unescape(text: &str) -> Result<String> {
    let mut result = String::with_capacity(text.len());
    let mut rest = text;
    while let Some(start) = rest.find('&') {
        result.push_str(&rest[..start]);
        let (entity, tail) = rest[start + 1..]
            .split_once(';')
            .ok_or_else(|| IoError::ParseError("Unterminated XML entity".to_string()))?;
        let code = match entity.strip_prefix('#') {
            Some(number) => match number.strip_prefix('x') {
                Some(digits) => u32::from_str_radix(digits, 16).ok(),
                None => number.parse().ok(),
            }
            .and_then(char::from_u32),
            None => match entity {
                "amp" => Some('&'),
                "lt" => Some('<'),
                "gt" => Some('>'),
                "quot" => Some('"'),
                "apos" => Some('\''),
                _ => None,
            },
        };
        result.push(code.ok_or_else(|| {
            IoError::ParseError("Unknown XML entity in VOTable file".to_string())
        })?);
        rest = tail;
    }
    result.push_str(rest);
    Ok(result)
}

struct XmlTag<'a> {
    /// Name without namespace prefix
    name: &'a str,
    attributes: Vec<(&'a str, String)>,
}

impl XmlTag<'_> {
    fn get(&self, attribute: &str) -> Option<String> {
        self.attributes
            .iter()
            .find(|(name, _)| *name == attribute)
            .map(|(_, value)| value.clone())
    }
}

enum XmlEvent<'a> {
    Start(XmlTag<'a>),
    End(&'a str),
    Text(String),
}

/// The part of XML that VOTable files use: elements, attributes, text, CDATA
/// and references. Declarations, comments and processing instructions are skipped.
struct XmlParser<'a> {
    rest: &'a str,
    /// Name of an empty element whose end has not been reported yet
    open_empty: Option<&'a str>,
}

impl<'a> XmlParser<'a> {
    fn next_event(&mut self) -> Result<Option<XmlEvent<'a>>> {
        if let Some(name) = self.open_empty.take() {
            return Ok(Some(XmlEvent::End(name)));
        }
        loop {
            if self.rest.is_empty() {
                return Ok(None);
            }
            if !self.rest.starts_with('<') {
                let end = self.rest.find('<').unwrap_or(self.rest.len());
                let (text, rest) = self.rest.split_at(end);
                self.rest = rest;
                return unescape(text).map(|text| Some(XmlEvent::Text(text)));
            }
            if let Some(rest) = self.rest.strip_prefix("<!--") {
                self.rest = rest;
                self.take_until("-->")?;
            } else if let Some(rest) = self.rest.strip_prefix("<![CDATA[") {
                self.rest = rest;
                let text = self.take_until("]]>")?;
                return Ok(Some(XmlEvent::Text(text.to_string())));
            } else if let Some(rest) = self.rest.strip_prefix("<?") {
                self.rest = rest;
                self.take_until("?>")?;
            } else if let Some(rest) = self.rest.strip_prefix("<!") {
                self.rest = rest;
                self.take_until(">")?;
            } else if let Some(rest) = self.rest.strip_prefix("</") {
                self.rest = rest;
                let name = self.take_until(">")?;
                return Ok(Some(XmlEvent::End(local_name(name.trim()))));
            } else {
                self.rest = &self.rest[1..];
                return self.start_tag().map(Some);
            }
        }
    }

    fn take_until(&mut self, end: &str) -> Result<&'a str> {
        let (taken, rest) = self.rest.split_once(end).ok_or_else(invalid_xml)?;
        self.rest = rest;
        Ok(taken)
    }

    /// Parse a start tag behind its `<`
    fn start_tag(&mut self) -> Result<XmlEvent<'a>> {
        let end = self
            .rest
            .find(|c: char| c.is_whitespace() || matches!(c, '/' | '>'))
            .ok_or_else(invalid_xml)?;
        let (name, rest) = self.rest.split_at(end);
        self.rest = rest;
        let mut attributes = Vec::new();
        loop {
            self.rest = self.rest.trim_start();
            if let Some(rest) = self.rest.strip_prefix('>') {
                self.rest = rest;
                break;
            }
            if let Some(rest) = self.rest.strip_prefix("/>") {
                self.rest = rest;
                self.open_empty = Some(local_name(name));
                break;
            }
            let attribute = self.take_until("=")?.trim();
            self.rest = self.rest.trim_start();
            let quote = match self.rest.chars().next() {
                Some('"') => "\"",
                Some('\'') => "'",
                _ => return Err(invalid_xml()),
            };
            self.rest = &self.rest[1..];
            attributes.push((attribute, unescape(self.take_until(quote)?)?));
        }
        Ok(XmlEvent::Start(XmlTag {
            name: local_name(name),
            attributes,
        }))
    }
}

fn local_name(name: &str) -> &str {
    name.rsplit_once(':').map_or(name, |(_, local)| local)
}

fn invalid_xml() -> IoError {
    IoError::ParseError("Invalid XML in VOTable file".to_string())
}

impl Default for VOTable {
    fn default() -> Self {
        Self::new()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn column(name: &str, datatype: &str, arraysize: Option<&str>) -> VOTableColumn {
        VOTableColumn {
            name: name.to_string(),
            datatype: datatype.to_string(),
            arraysize: arraysize.map(str::to_string),
            unit: Some("km/s".to_string()),
            description: Some("a < b & \"c\"".to_string()),
            ucd: None,
        }
    }

    #[test]
    fn written_tables_are_read_back() {
        let mut table = VOTable::new();
        table
            .metadata
            .insert("origin".to_string(), "<test>".to_string());
        table.add_column(column("id", "long", None));
        table.add_column(column("x & y", "double", None));
        table.add_column(column("text", "char", Some("*")));
        table.add_column(column("vector", "float", Some("2")));
        table.add_column(column("flag", "boolean", None));
        for (id, x, text, flag) in [
            (i64::MIN, 0.1, "a <b> & 'c'", true),
            (2, f64::NEG_INFINITY, "  two\nlines", false),
        ] {
            let vector = vec![VOTableValue::Float(1.5), VOTableValue::Float(-2e-30)];
            table
                .add_row(vec![
                    VOTableValue::Integer(id),
                    VOTableValue::Double(x),
                    VOTableValue::String(text.to_string()),
                    VOTableValue::Array(vector),
                    VOTableValue::Boolean(flag),
                ])
                .expect("row");
        }
        table.add_row(vec![VOTableValue::Null; 5]).expect("row");

        let file = tempfile::NamedTempFile::new().expect("file");
        table.write(file.path()).expect("write");
        let read = VOTable::read(file.path()).expect("read");
        assert_eq!(read.metadata, table.metadata);
        assert_eq!(read.data, table.data);
        for (read, written) in read.columns.iter().zip(&table.columns) {
            assert_eq!(read.name, written.name);
            assert_eq!(read.datatype, written.datatype);
            assert_eq!(read.arraysize, written.arraysize);
            assert_eq!(read.unit, written.unit);
            assert_eq!(read.description, written.description);
        }
    }

    #[test]
    fn foreign_tables() {
        let table = VOTable::parse(
            r#"<?xml version='1.0'?><!-- <TABLE> --><!DOCTYPE VOTABLE>
            <v:VOTABLE xmlns:v="http://www.ivoa.net/xml/VOTable/v1.3"><v:RESOURCE><v:TABLE>
            <v:FIELD name='n' datatype='int'><v:VALUES null="-99"/></v:FIELD>
            <v:FIELD name='c' datatype='doubleComplex'/>
            <v:FIELD name='s' datatype='char' arraysize='3'/>
            <v:DATA><v:TABLEDATA>
            <v:TR><v:TD> 0x1F </v:TD><v:TD>1 -2</v:TD><v:TD><![CDATA[<&>]]></v:TD></v:TR>
            <v:TR><v:TD>-99</v:TD><v:TD></v:TD><v:TD>&#65;&#x42;</v:TD></v:TR>
            </v:TABLEDATA></v:DATA></v:TABLE></v:RESOURCE></v:VOTABLE>"#,
        )
        .expect("table");
        let complex = vec![VOTableValue::Double(1.0), VOTableValue::Double(-2.0)];
        assert_eq!(
            table.data,
            [
                vec![
                    VOTableValue::Integer(31),
                    VOTableValue::Array(complex),
                    VOTableValue::String("<&>".to_string())
                ],
                vec![
                    VOTableValue::Null,
                    VOTableValue::Null,
                    VOTableValue::String("AB".to_string())
                ]
            ]
        );
    }

    #[test]
    fn unreadable_content_is_an_error() {
        let table = |fields: &str, data: &str| {
            VOTable::parse(&format!(
                "<VOTABLE><RESOURCE><TABLE>{fields}<DATA>{data}</DATA></TABLE></RESOURCE></VOTABLE>"
            ))
        };
        let field = "<FIELD name='n' datatype='int'/>";
        let rows = |row: &str| format!("<TABLEDATA><TR>{row}</TR></TABLEDATA>");
        assert!(table(field, &rows("<TD>1</TD>")).is_ok());
        assert!(table(field, &rows("<TD>1.5</TD>")).is_err());
        assert!(table(field, &rows("<TD>1</TD><TD>1</TD>")).is_err());
        assert!(table(field, &rows("")).is_err());
        assert!(table(field, "<BINARY2/>").is_err());
        assert!(table("<FIELD name='n' datatype='x'/>", &rows("<TD>1</TD>")).is_err());
        for content in [
            "",
            "text",
            "<html></html>",
            "<VOTABLE><TABLE>",
            "<VOTABLE a",
            "<",
        ] {
            assert!(VOTable::parse(content).is_err(), "{content}");
        }
        assert!(VOTable::read("/nonexistent.xml").is_err());
    }
}
