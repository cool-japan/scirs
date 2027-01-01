//! Harwell-Boeing sparse matrix format support
//!
//! The Harwell-Boeing format is a standard format for storing sparse matrices,
//! particularly used in the scientific computing community. It stores matrices
//! in column-compressed sparse (CCS) format.
//!
//! This implementation provides:
//! - Reading and writing Harwell-Boeing files
//! - Support for real and complex matrices
//! - Assembled matrices; elemental ones and sparse right-hand sides are an error
//! - Conversion to/from other sparse matrix formats
//!
//! The format specification:
//! - Line 1: Title (72 characters), key (8 characters)
//! - Line 2: totcrd, ptrcrd, indcrd, valcrd, rhscrd
//! - Line 3: mxtype, nrow, ncol, nnzero, neltvl
//! - Line 4: ptrfmt, indfmt, valfmt, rhsfmt
//! - Line 5: (optional) rhstyp, nrhs, nrhsix
//! - Data: column pointers, row indices, values, right-hand sides
//!
//! Each part of the data is in the Fortran format that line 4 names for it, whose fields need no
//! space between them (Duff, Grimes & Lewis, "Users' Guide for the Harwell-Boeing Sparse Matrix
//! Collection", 1992).

use scirs2_core::ndarray::{Array1, Array2};
use std::fs::File;
use std::io::{BufRead, BufReader, BufWriter, Write};
use std::path::Path;
use std::str::FromStr;

use crate::error::{IoError, Result};

mod fortran;

use fortran::Format;

/// Harwell-Boeing matrix type
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum HBMatrixType {
    /// Real unsymmetric matrix
    RealUnsymmetric,
    /// Real symmetric matrix
    RealSymmetric,
    /// Real symmetric positive definite matrix
    RealSymmetricPositiveDefinite,
    /// Real skew-symmetric matrix
    RealSkewSymmetric,
    /// Complex unsymmetric matrix
    ComplexUnsymmetric,
    /// Complex symmetric matrix
    ComplexSymmetric,
    /// Complex hermitian matrix
    ComplexHermitian,
    /// Complex skew-symmetric matrix
    ComplexSkewSymmetric,
    /// Pattern only (no values)
    Pattern,
}

impl FromStr for HBMatrixType {
    type Err = IoError;

    fn from_str(s: &str) -> Result<Self> {
        let code = s.trim().to_ascii_uppercase();
        if code.len() == 3 && code.ends_with('E') {
            return Err(IoError::FormatError(format!(
                "Elemental matrices are not supported: {s}"
            )));
        }
        match code.as_str() {
            "RUA" | "RRA" => Ok(HBMatrixType::RealUnsymmetric),
            "RSA" => Ok(HBMatrixType::RealSymmetric),
            "RSP" => Ok(HBMatrixType::RealSymmetricPositiveDefinite),
            "RZA" | "RSS" => Ok(HBMatrixType::RealSkewSymmetric),
            "CUA" | "CRA" => Ok(HBMatrixType::ComplexUnsymmetric),
            "CSA" => Ok(HBMatrixType::ComplexSymmetric),
            "CHA" => Ok(HBMatrixType::ComplexHermitian),
            "CZA" | "CSS" => Ok(HBMatrixType::ComplexSkewSymmetric),
            pattern if pattern.len() == 3 && pattern.starts_with('P') => Ok(HBMatrixType::Pattern),
            _ => Err(IoError::FormatError(format!("Unknown matrix type: {s}"))),
        }
    }
}

impl HBMatrixType {
    /// Number of reals for each entry
    fn reals(self) -> usize {
        match self {
            HBMatrixType::Pattern => 0,
            HBMatrixType::ComplexUnsymmetric
            | HBMatrixType::ComplexSymmetric
            | HBMatrixType::ComplexHermitian
            | HBMatrixType::ComplexSkewSymmetric => 2,
            _ => 1,
        }
    }
}

impl std::fmt::Display for HBMatrixType {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            HBMatrixType::RealUnsymmetric => write!(f, "RUA"),
            HBMatrixType::RealSymmetric => write!(f, "RSA"),
            HBMatrixType::RealSymmetricPositiveDefinite => write!(f, "RSP"),
            HBMatrixType::RealSkewSymmetric => write!(f, "RZA"),
            HBMatrixType::ComplexUnsymmetric => write!(f, "CUA"),
            HBMatrixType::ComplexSymmetric => write!(f, "CSA"),
            HBMatrixType::ComplexHermitian => write!(f, "CHA"),
            HBMatrixType::ComplexSkewSymmetric => write!(f, "CZA"),
            HBMatrixType::Pattern => write!(f, "PUA"),
        }
    }
}

/// Harwell-Boeing file header
#[derive(Debug, Clone)]
pub struct HBHeader {
    /// Title (up to 72 characters)
    pub title: String,
    /// Key (up to 8 characters)
    pub key: String,
    /// Total number of lines after the header
    pub totcrd: usize,
    /// Number of lines for column pointers
    pub ptrcrd: usize,
    /// Number of lines for row indices
    pub indcrd: usize,
    /// Number of lines for values
    pub valcrd: usize,
    /// Number of lines for right-hand sides
    pub rhscrd: usize,
    /// Matrix type
    pub mxtype: HBMatrixType,
    /// Number of rows
    pub nrow: usize,
    /// Number of columns
    pub ncol: usize,
    /// Number of non-zero entries
    pub nnzero: usize,
    /// Number of elemental matrix entries
    pub neltvl: usize,
    /// Format for column pointers
    pub ptrfmt: String,
    /// Format for row indices
    pub indfmt: String,
    /// Format for values
    pub valfmt: String,
    /// Format for right-hand sides
    pub rhsfmt: String,
}

/// Harwell-Boeing sparse matrix
#[derive(Debug, Clone)]
pub struct HBSparseMatrix<T> {
    /// File header
    pub header: HBHeader,
    /// Column pointers (size ncol + 1)
    pub colptr: Vec<usize>,
    /// Row indices (size nnzero)
    pub rowind: Vec<usize>,
    /// Values (size nnzero, if not pattern matrix; real and imaginary parts in turn, so twice as
    /// many, for a complex matrix)
    pub values: Option<Vec<T>>,
    /// Right-hand side vectors (optional)
    pub rhs: Option<Array2<T>>,
}

impl HBHeader {
    /// Parse the first four lines of a Harwell-Boeing file. If `rhscrd` is not zero, a fifth one
    /// about the right-hand sides follows.
    pub fn parse_header<R: BufRead>(reader: &mut R) -> Result<Self> {
        let first = header_line(reader)?;
        let (title, key) = (columns(&first, 0, 72), columns(&first, 72, 80));

        let counts = header_line(reader)?;
        let count = |i: usize, name: &str| header_number(&counts, i * 14, name);
        let dimensions = header_line(reader)?;
        let dimension = |i: usize, name: &str| header_number(&dimensions, 14 * (i + 1), name);

        let formats = header_line(reader)?;
        let format = |start, end| columns(&formats, start, end).to_string();
        Ok(HBHeader {
            title: title.to_string(),
            key: key.to_string(),
            totcrd: count(0, "totcrd")?,
            ptrcrd: count(1, "ptrcrd")?,
            indcrd: count(2, "indcrd")?,
            valcrd: count(3, "valcrd")?,
            rhscrd: count(4, "rhscrd")?,
            mxtype: HBMatrixType::from_str(columns(&dimensions, 0, 3))?,
            nrow: dimension(0, "nrow")?,
            ncol: dimension(1, "ncol")?,
            nnzero: dimension(2, "nnzero")?,
            neltvl: dimension(3, "neltvl")?,
            ptrfmt: format(0, 16),
            indfmt: format(16, 32),
            valfmt: format(32, 52),
            rhsfmt: format(52, 72),
        })
    }

    /// Write the first four lines of a Harwell-Boeing file
    pub fn write_header<W: Write>(&self, writer: &mut W) -> Result<()> {
        let cut = |text: &str, length: usize| -> String {
            text.chars()
                .map(|c| {
                    if c.is_ascii() && !c.is_control() {
                        c
                    } else {
                        '?'
                    }
                })
                .take(length)
                .collect()
        };
        for (name, format, length) in [
            ("ptrfmt", &self.ptrfmt, 16),
            ("indfmt", &self.indfmt, 16),
            ("valfmt", &self.valfmt, 20),
            ("rhsfmt", &self.rhsfmt, 20),
        ] {
            if format.len() > length {
                return Err(IoError::FormatError(format!(
                    "{name} has more than {length} characters: {format}"
                )));
            }
        }
        let text = format!(
            "{:<72}{:<8}\n{:>14}{:>14}{:>14}{:>14}{:>14}\n{:<14}{:>14}{:>14}{:>14}{:>14}\n\
             {:<16}{:<16}{:<20}{:<20}\n",
            cut(&self.title, 72),
            cut(&self.key, 8),
            self.totcrd,
            self.ptrcrd,
            self.indcrd,
            self.valcrd,
            self.rhscrd,
            self.mxtype.to_string(),
            self.nrow,
            self.ncol,
            self.nnzero,
            self.neltvl,
            self.ptrfmt,
            self.indfmt,
            self.valfmt,
            self.rhsfmt
        );
        writer
            .write_all(text.as_bytes())
            .map_err(|e| IoError::FileError(e.to_string()))
    }
}

fn header_line<R: BufRead>(reader: &mut R) -> Result<String> {
    let mut line = String::new();
    let length = reader
        .read_line(&mut line)
        .map_err(|e| IoError::FileError(e.to_string()))?;
    if length == 0 {
        return Err(IoError::FormatError("Incomplete header".to_string()));
    }
    Ok(line.trim_end().to_string())
}

/// The text in some columns of a line, which can be shorter
fn columns(line: &str, start: usize, end: usize) -> &str {
    let end = end.min(line.len());
    line.get(start.min(end)..end).unwrap_or("").trim()
}

/// A number with fourteen columns. Fortran reads blanks as zero.
fn header_number(line: &str, start: usize, name: &str) -> Result<usize> {
    match columns(line, start, start + 14) {
        "" => Ok(0),
        text => text
            .parse()
            .map_err(|_| IoError::FormatError(format!("Invalid {name}: {text:?}"))),
    }
}

/// Read a Harwell-Boeing sparse matrix file
///
/// # Arguments
///
/// * `path` - Path to the Harwell-Boeing file
///
/// # Returns
///
/// * `Result<HBSparseMatrix<f64>>` - The sparse matrix or an error
///
/// # Examples
///
/// ```no_run
/// use scirs2_io::harwell_boeing::read_harwell_boeing;
///
/// let matrix = read_harwell_boeing("matrix.hb").expect("Operation failed");
/// println!("Matrix: {}x{} with {} non-zeros", matrix.header.nrow, matrix.header.ncol, matrix.header.nnzero);
/// ```
#[allow(dead_code)]
pub fn read_harwell_boeing<P: AsRef<Path>>(path: P) -> Result<HBSparseMatrix<f64>> {
    let file = File::open(path).map_err(|e| IoError::FileError(e.to_string()))?;
    let mut reader = BufReader::new(file);

    // Parse header
    let header = HBHeader::parse_header(&mut reader)?;

    let rhs_type = if header.rhscrd > 0 {
        let line = header_line(&mut reader)?;
        let count = header_number(&line, 14, "nrhs")?;
        if count > 0 && !columns(&line, 0, 1).eq_ignore_ascii_case("F") {
            return Err(IoError::FormatError(
                "Only full right-hand sides are supported".to_string(),
            ));
        }
        if count > 0 && header.mxtype.reals() == 2 {
            return Err(IoError::FormatError(
                "Complex right-hand sides are not supported".to_string(),
            ));
        }
        count
    } else {
        0
    };

    let pointers = header
        .ncol
        .checked_add(1)
        .ok_or_else(|| IoError::FormatError("Invalid ncol".to_string()))?;
    let integer = |field: &str| field.parse::<usize>().ok()?.checked_sub(1);
    let colptr = Format::parse(&header.ptrfmt)?.read(&mut reader, pointers, integer)?;
    let rowind = Format::parse(&header.indfmt)?.read(&mut reader, header.nnzero, integer)?;
    check_structure(&header, &colptr, &rowind)?;

    // A file can leave out the values of a matrix that is no pattern.
    let values = if header.mxtype == HBMatrixType::Pattern || header.valcrd == 0 {
        None
    } else {
        let format = Format::parse(&header.valfmt)?;
        let count = header
            .nnzero
            .checked_mul(header.mxtype.reals())
            .ok_or_else(|| IoError::FormatError("Invalid nnzero".to_string()))?;
        Some(format.read(&mut reader, count, |field| format.parse_real(field))?)
    };

    // Starting guesses and solutions can follow them in the file.
    let rhs = if rhs_type > 0 {
        let format = Format::parse(&header.rhsfmt)?;
        let count = header
            .nrow
            .checked_mul(rhs_type)
            .ok_or_else(|| IoError::FormatError("Invalid nrhs".to_string()))?;
        let data = format.read(&mut reader, count, |field| format.parse_real(field))?;
        // One vector after the other
        let transposed = Array2::from_shape_vec((rhs_type, header.nrow), data)
            .map_err(|e| IoError::FormatError(e.to_string()))?;
        Some(transposed.reversed_axes().as_standard_layout().into_owned())
    } else {
        None
    };

    Ok(HBSparseMatrix {
        header,
        colptr,
        rowind,
        values,
        rhs,
    })
}

fn check_structure(header: &HBHeader, colptr: &[usize], rowind: &[usize]) -> Result<()> {
    let problem = if header.ncol.checked_add(1) != Some(colptr.len()) {
        format!(
            "{} column pointers for {} columns",
            colptr.len(),
            header.ncol
        )
    } else if rowind.len() != header.nnzero {
        format!("{} row indices for {} entries", rowind.len(), header.nnzero)
    } else if colptr.first() != Some(&0)
        || colptr.last() != Some(&header.nnzero)
        || colptr.windows(2).any(|pair| pair[0] > pair[1])
    {
        "The column pointers do not grow from zero to the number of entries".to_string()
    } else if let Some(row) = rowind.iter().find(|&&row| row >= header.nrow) {
        format!("The row index {row} of a matrix with {} rows", header.nrow)
    } else {
        return Ok(());
    };
    Err(IoError::FormatError(problem))
}

/// The format of the header if the numbers up to `largest` fit, or one where they do
fn integer_format(text: &str, largest: usize) -> Format {
    let width = largest.to_string().len();
    Format::parse(text)
        .ok()
        .filter(|format| format.is_integer() && format!("{format}").len() <= 16)
        .filter(|format| format.width() > width)
        .unwrap_or_else(|| {
            let width = (width + 1).max(10);
            Format::integers(80 / width, width)
        })
}

fn real_format(text: &str) -> Format {
    Format::parse(text)
        .ok()
        .filter(|format| !format.is_integer() && format!("{format}").len() <= 20)
        .unwrap_or_else(Format::exact_reals)
}

/// Write a Harwell-Boeing sparse matrix file
///
/// The formats are those of the header, and decide with how many digits the values are written;
/// where one is missing or too narrow for the integers, a wide enough one takes its place. The
/// numbers of lines in the file's header are counted anew.
///
/// # Arguments
///
/// * `path` - Path to the output file
/// * `matrix` - The sparse matrix to write
///
/// # Returns
///
/// * `Result<()>` - Success or an error
///
/// # Examples
///
/// ```no_run
/// use scirs2_io::harwell_boeing::{write_harwell_boeing, HBSparseMatrix, HBHeader, HBMatrixType};
///
/// # let header = HBHeader {
/// #     title: "Test matrix".to_string(),
/// #     key: "TEST".to_string(),
/// #     totcrd: 10, ptrcrd: 1, indcrd: 1, valcrd: 1, rhscrd: 0,
/// #     mxtype: HBMatrixType::RealUnsymmetric,
/// #     nrow: 2, ncol: 2, nnzero: 2, neltvl: 0,
/// #     ptrfmt: "(3I8)".to_string(), indfmt: "(2I8)".to_string(),
/// #     valfmt: "(2E16.8)".to_string(), rhsfmt: String::new(),
/// # };
/// # let matrix = HBSparseMatrix {
/// #     header, colptr: vec![0, 1, 2], rowind: vec![0, 1],
/// #     values: Some(vec![1.0, 2.0]), rhs: None,
/// # };
/// write_harwell_boeing("output.hb", &matrix).expect("Operation failed");
/// ```
#[allow(dead_code)]
pub fn write_harwell_boeing<P: AsRef<Path>>(path: P, matrix: &HBSparseMatrix<f64>) -> Result<()> {
    check_structure(&matrix.header, &matrix.colptr, &matrix.rowind)?;
    let mut header = matrix.header.clone();
    let invalid = |message: String| Err(IoError::FormatError(message));
    let ptrfmt = integer_format(&header.ptrfmt, header.nnzero + 1);
    let indfmt = integer_format(&header.indfmt, header.nrow);
    header.ptrfmt = ptrfmt.to_string();
    header.indfmt = indfmt.to_string();
    header.ptrcrd = ptrfmt.lines(matrix.colptr.len());
    header.indcrd = indfmt.lines(matrix.rowind.len());

    let values = matrix.values.as_deref().unwrap_or_default();
    let expected = header.nnzero * header.mxtype.reals();
    if matrix.values.is_some() && values.len() != expected {
        return invalid(format!("{} values instead of {expected}", values.len()));
    }
    let valfmt = real_format(&header.valfmt);
    header.valcrd = valfmt.lines(values.len());
    header.valfmt = if values.is_empty() {
        String::new()
    } else {
        valfmt.to_string()
    };

    let rhsfmt = real_format(&header.rhsfmt);
    let rhs = matrix.rhs.as_ref().filter(|rhs| !rhs.is_empty());
    if let Some(rhs) = rhs {
        if rhs.nrows() != header.nrow || header.mxtype.reals() == 2 {
            return invalid(format!(
                "Right-hand sides of the shape {:?} for a matrix {} with {} rows",
                rhs.dim(),
                header.mxtype,
                header.nrow
            ));
        }
    }
    header.rhscrd = rhs.map_or(0, |rhs| rhsfmt.lines(rhs.len()));
    header.rhsfmt = rhs.map_or_else(String::new, |_| rhsfmt.to_string());
    header.totcrd = header.ptrcrd + header.indcrd + header.valcrd + header.rhscrd;

    let file = File::create(path).map_err(|e| IoError::FileError(e.to_string()))?;
    let mut writer = BufWriter::new(file);
    header.write_header(&mut writer)?;
    if let Some(rhs) = rhs {
        writeln!(writer, "{:<14}{:>14}{:>14}", "F", rhs.ncols(), 0)
            .map_err(|e| IoError::FileError(e.to_string()))?;
    }
    ptrfmt.write_integers(&mut writer, &matrix.colptr)?;
    indfmt.write_integers(&mut writer, &matrix.rowind)?;
    valfmt.write_reals(&mut writer, values)?;
    if let Some(rhs) = rhs {
        let data: Vec<f64> = rhs.t().iter().copied().collect();
        rhsfmt.write_reals(&mut writer, &data)?;
    }

    writer
        .flush()
        .map_err(|e| IoError::FileError(e.to_string()))?;

    Ok(())
}

/// Convert from Harwell-Boeing format to column-compressed sparse (CCS) format
///
/// # Arguments
///
/// * `matrix` - The Harwell-Boeing matrix
///
/// # Returns
///
/// * `(Array1<usize>, Array1<usize>, Array1<f64>)` - Column pointers, row indices, and values
#[allow(dead_code)]
pub fn hb_to_ccs(matrix: &HBSparseMatrix<f64>) -> (Array1<usize>, Array1<usize>, Array1<f64>) {
    let colptr = Array1::from(matrix.colptr.clone());
    let rowind = Array1::from(matrix.rowind.clone());
    let values = if let Some(ref vals) = matrix.values {
        Array1::from(vals.clone())
    } else {
        Array1::from(vec![1.0; matrix.rowind.len()]) // Pattern matrix
    };

    (colptr, rowind, values)
}

/// Create a Harwell-Boeing matrix from column-compressed sparse (CCS) format
///
/// # Arguments
///
/// * `colptr` - Column pointers
/// * `rowind` - Row indices
/// * `values` - Values
/// * `shape` - Matrix shape (rows, cols)
/// * `title` - Matrix title
/// * `key` - Matrix key
/// * `mxtype` - Matrix type
///
/// # Returns
///
/// * `HBSparseMatrix<f64>` - The Harwell-Boeing matrix
#[allow(dead_code)]
pub fn ccs_to_hb(
    colptr: &Array1<usize>,
    rowind: &Array1<usize>,
    values: &Array1<f64>,
    shape: (usize, usize),
    title: String,
    key: String,
    mxtype: HBMatrixType,
) -> HBSparseMatrix<f64> {
    ccs_to_hb_with_rhs(colptr, rowind, values, shape, title, key, mxtype, None)
}

/// Create a Harwell-Boeing matrix from CCS format with optional RHS vectors
///
/// # Arguments
///
/// * `colptr` - Column pointers
/// * `rowind` - Row indices
/// * `values` - Values
/// * `shape` - Matrix shape (rows, cols)
/// * `title` - Matrix title
/// * `key` - Matrix key
/// * `mxtype` - Matrix type
/// * `rhs` - Optional right-hand side vectors
///
/// # Returns
///
/// * `HBSparseMatrix<f64>` - The Harwell-Boeing matrix
#[allow(dead_code)]
pub fn ccs_to_hb_with_rhs(
    colptr: &Array1<usize>,
    rowind: &Array1<usize>,
    values: &Array1<f64>,
    shape: (usize, usize),
    title: String,
    key: String,
    mxtype: HBMatrixType,
    rhs: Option<Array2<f64>>,
) -> HBSparseMatrix<f64> {
    let (nrow, ncol) = shape;
    let nnzero = rowind.len();

    let integers = Format::integers(8, 10);
    let reals = Format::exact_reals();
    let rhscrd = rhs.as_ref().map_or(0, |rhs| reals.lines(rhs.len()));
    let ptrcrd = integers.lines(ncol + 1);
    let indcrd = integers.lines(nnzero);
    let valcrd = reals.lines(nnzero * mxtype.reals());
    let totcrd = ptrcrd + indcrd + valcrd + rhscrd;

    let header = HBHeader {
        title,
        key,
        totcrd,
        ptrcrd,
        indcrd,
        valcrd,
        rhscrd,
        mxtype,
        nrow,
        ncol,
        nnzero,
        neltvl: 0,
        ptrfmt: integers.to_string(),
        indfmt: integers.to_string(),
        valfmt: if valcrd == 0 {
            String::new()
        } else {
            reals.to_string()
        },
        rhsfmt: if rhscrd == 0 {
            String::new()
        } else {
            reals.to_string()
        },
    };

    HBSparseMatrix {
        header,
        colptr: colptr.to_vec(),
        rowind: rowind.to_vec(),
        values: if mxtype == HBMatrixType::Pattern {
            None
        } else {
            Some(values.to_vec())
        },
        rhs,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn testmatrix_type_parsing() {
        assert_eq!(
            HBMatrixType::from_str("RUA").expect("Operation failed"),
            HBMatrixType::RealUnsymmetric
        );
        assert_eq!(
            HBMatrixType::from_str("RSA").expect("Operation failed"),
            HBMatrixType::RealSymmetric
        );
        assert_eq!(
            HBMatrixType::from_str("CUA").expect("Operation failed"),
            HBMatrixType::ComplexUnsymmetric
        );
        assert_eq!(
            HBMatrixType::from_str("PUA").expect("Operation failed"),
            HBMatrixType::Pattern
        );
    }

    #[test]
    fn testmatrix_type_display() {
        assert_eq!(HBMatrixType::RealUnsymmetric.to_string(), "RUA");
        assert_eq!(HBMatrixType::ComplexHermitian.to_string(), "CHA");
        assert_eq!(HBMatrixType::Pattern.to_string(), "PUA");
    }

    #[test]
    fn test_ccs_conversion() {
        // Create test data
        let colptr = Array1::from(vec![0, 2, 4]);
        let rowind = Array1::from(vec![0, 1, 0, 1]);
        let values = Array1::from(vec![1.0, 2.0, 3.0, 4.0]);

        // Convert to HB format
        let hbmatrix = ccs_to_hb(
            &colptr,
            &rowind,
            &values,
            (2, 2),
            "Test matrix".to_string(),
            "TEST".to_string(),
            HBMatrixType::RealUnsymmetric,
        );

        // Verify
        assert_eq!(hbmatrix.header.nrow, 2);
        assert_eq!(hbmatrix.header.ncol, 2);
        assert_eq!(hbmatrix.header.nnzero, 4);
        assert_eq!(hbmatrix.colptr, vec![0, 2, 4]);
        assert_eq!(hbmatrix.rowind, vec![0, 1, 0, 1]);
        assert_eq!(
            hbmatrix.values.as_ref().expect("Operation failed"),
            &vec![1.0, 2.0, 3.0, 4.0]
        );

        // Convert back to CCS
        let (new_colptr, new_rowind, new_values) = hb_to_ccs(&hbmatrix);

        assert_eq!(new_colptr, colptr);
        assert_eq!(new_rowind, rowind);
        assert_eq!(new_values, values);
    }

    #[test]
    fn test_patternmatrix() {
        let colptr = Array1::from(vec![0, 1, 2]);
        let rowind = Array1::from(vec![0, 1]);
        let values = Array1::from(vec![1.0, 1.0]); // Will be ignored for pattern matrix

        let hbmatrix = ccs_to_hb(
            &colptr,
            &rowind,
            &values,
            (2, 2),
            "Pattern matrix".to_string(),
            "PATTERN".to_string(),
            HBMatrixType::Pattern,
        );

        assert_eq!(hbmatrix.header.mxtype, HBMatrixType::Pattern);
        assert!(hbmatrix.values.is_none());
        assert_eq!(hbmatrix.header.valcrd, 0);
    }

    #[test]
    fn test_header_fields() {
        let header = HBHeader {
            title: "Test matrix for unit testing".to_string(),
            key: "TESTKEY".to_string(),
            totcrd: 10,
            ptrcrd: 1,
            indcrd: 1,
            valcrd: 1,
            rhscrd: 0,
            mxtype: HBMatrixType::RealSymmetric,
            nrow: 100,
            ncol: 100,
            nnzero: 500,
            neltvl: 0,
            ptrfmt: "(8I10)".to_string(),
            indfmt: "(8I10)".to_string(),
            valfmt: "(4E20.12)".to_string(),
            rhsfmt: String::new(),
        };

        assert_eq!(header.title, "Test matrix for unit testing");
        assert_eq!(header.key, "TESTKEY");
        assert_eq!(header.mxtype, HBMatrixType::RealSymmetric);
        assert_eq!(header.nrow, 100);
        assert_eq!(header.ncol, 100);
        assert_eq!(header.nnzero, 500);
    }

    fn matrix(
        mxtype: HBMatrixType,
        values: Vec<f64>,
        rhs: Option<Array2<f64>>,
    ) -> HBSparseMatrix<f64> {
        ccs_to_hb_with_rhs(
            &Array1::from(vec![0, 2, 2, 3, 5]),
            &Array1::from(vec![0, 4, 1, 2, 3]),
            &Array1::from(values),
            (5, 4),
            "A title".to_string(),
            "KEY".to_string(),
            mxtype,
            rhs,
        )
    }

    /// Every bit of the values is the same after writing and reading.
    #[test]
    fn test_written_files_are_read() {
        let directory = tempfile::tempdir().expect("a directory");
        let path = directory.path().join("matrix.hb");
        let values = vec![
            1.0 / 3.0,
            -2.2250738585072014e-308,
            1.7976931348623157e308,
            0.0,
            -5e-324,
        ];
        let rhs = Array2::from_shape_fn((5, 3), |(i, j)| (i as f64 + 0.1).powi(j as i32 - 1));
        for rhs in [None, Some(rhs)] {
            let original = matrix(HBMatrixType::RealUnsymmetric, values.clone(), rhs);
            write_harwell_boeing(&path, &original).expect("written");
            let found = read_harwell_boeing(&path).expect("read");
            assert_eq!(found.colptr, original.colptr);
            assert_eq!(found.rowind, original.rowind);
            assert_eq!(found.values, original.values);
            assert_eq!(found.rhs, original.rhs);
            assert_eq!(
                format!("{:?}", found.header),
                format!("{:?}", original.header)
            );
            let text = std::fs::read_to_string(&path).expect("text");
            let header = if original.rhs.is_some() { 5 } else { 4 };
            assert_eq!(text.lines().count(), header + found.header.totcrd);
        }
        let pattern = matrix(HBMatrixType::Pattern, Vec::new(), None);
        write_harwell_boeing(&path, &pattern).expect("written");
        let found = read_harwell_boeing(&path).expect("read");
        assert!(found.values.is_none() && found.rowind == pattern.rowind);

        let parts: Vec<f64> = (0..10).map(f64::from).collect();
        let complex = matrix(HBMatrixType::ComplexUnsymmetric, parts.clone(), None);
        write_harwell_boeing(&path, &complex).expect("written");
        assert_eq!(
            read_harwell_boeing(&path).expect("read").values,
            Some(parts)
        );

        let skew = matrix(HBMatrixType::RealSkewSymmetric, values.clone(), None);
        write_harwell_boeing(&path, &skew).expect("written");
        let found = read_harwell_boeing(&path).expect("read").header.mxtype;
        assert_eq!(found, HBMatrixType::RealSkewSymmetric);

        let mut narrow = matrix(
            HBMatrixType::RealUnsymmetric,
            vec![1.5, -2.0, 0.25, 3.0, 4.0],
            None,
        );
        narrow.header.ptrfmt = "(40I1)".to_string();
        narrow.header.valfmt = "(1P,2D12.3)".to_string();
        write_harwell_boeing(&path, &narrow).expect("written");
        let text = std::fs::read_to_string(&path).expect("text");
        assert!(text.contains("\n   1.500D+00  -2.000D+00\n"), "{text}");
        assert_eq!(
            read_harwell_boeing(&path).expect("read").values,
            narrow.values
        );

        let mut wrong = matrix(HBMatrixType::RealUnsymmetric, values, None);
        wrong.rowind[1] = 5;
        assert!(write_harwell_boeing(&path, &wrong).is_err());
    }

    /// A file as Fortran programs write it, without spaces between the fields
    #[test]
    fn test_fixed_width_fields() {
        let directory = tempfile::tempdir().expect("a directory");
        let path = directory.path().join("fortran.rsa");
        let counts = |n: &[usize]| n.iter().map(|n| format!("{n:>14}")).collect::<String>();
        let text = [
            format!("{:<72}{:<8}", "SYMMETRIC MATRIX, WITH SPACES", "MY KEY"),
            counts(&[6, 1, 1, 2, 1]),
            format!("RSA{:11}{}", "", counts(&[3, 3, 4, 0])),
            format!(
                "{:<16}{:<16}{:<20}{:<20}",
                "(3I3)", "(4I3)", "(1P,2D11.4)", "(4F8.3)"
            ),
            format!("F{:13}{}", "", counts(&[1, 0])),
            "  1  3  4\n  5".to_string(),
            "  1  3  2  3".to_string(),
            " 1.5000D+00-2.5000D-01\n 1.0000+100 2.50E+00".to_string(),
            "   1.000    2000  -0.125\n".to_string(),
        ]
        .join("\n");
        std::fs::write(&path, &text).expect("written");
        let found = read_harwell_boeing(&path).expect("read");
        assert_eq!(found.header.title, "SYMMETRIC MATRIX, WITH SPACES");
        assert_eq!(found.header.key, "MY KEY");
        assert_eq!(found.colptr, [0, 2, 3, 4]);
        assert_eq!(found.rowind, [0, 2, 1, 2]);
        assert_eq!(found.values, Some(vec![1.5, -0.25, 1e100, 2.5]));
        let rhs = found.rhs.expect("a right-hand side");
        assert_eq!(rhs.iter().copied().collect::<Vec<_>>(), [1.0, 2.0, -0.125]);

        let cut = text.len() - 40;
        std::fs::write(&path, &text[..cut]).expect("written");
        assert!(read_harwell_boeing(&path).is_err());
    }

    /// Lines of `scipy.io.hb_write`, whose numbers are narrower than its format says
    #[test]
    fn test_fields_narrower_than_the_format() {
        let format = fortran::Format::parse("(3E25.16)").expect("format");
        let read = |text: &str, count| {
            format.read(&mut text.as_bytes(), count, |field| {
                format.parse_real(field)
            })
        };
        let text = " -1.8845861627863284E+04  1.4064453500706051E+05 -8.5962451510301779E+05\n \
                    -2.3557638659673419E+07 -5.0399687215030417E-04\n";
        let expected = [
            -1.8845861627863284e4,
            1.4064453500706051e5,
            -8.5962451510301779e5,
            -2.3557638659673419e7,
            -5.0399687215030417e-4,
        ];
        assert_eq!(read(text, 5).expect("numbers"), expected);
        assert!(read(text, 6).is_err());
        assert!(read(" 1.0E+00 2.0E+00 x\n", 3).is_err());
    }

    #[test]
    fn test_fortran_formats() {
        for (text, normal) in [
            ("(16I5)", "(16I5)"),
            ("(1P,5E15.8)", "(1P,5E15.8)"),
            ("(1p5d16.8)", "(1P,5D16.8)"),
            ("( 10F7.1 )", "(10F7.1)"),
            ("(3E25.16E3)", "(3E25.16)"),
            ("(4(G20.10))", "(4G20.10)"),
            ("(I8)", "(1I8)"),
        ] {
            assert_eq!(Format::parse(text).expect(text).to_string(), normal);
        }
        for text in ["", "16I5", "(A8)", "(0I5)", "(4I5,F3.1)", "(5E)"] {
            assert!(Format::parse(text).is_err(), "{text}");
        }
        // Without a point, the last digits are decimals; the scale factor divides then, too.
        let format = Format::parse("(2P,4F8.3)").expect("a format");
        assert_eq!(format.parse_real("12345"), Some(0.12345));
        assert_eq!(format.parse_real("1.5-3"), Some(0.0015));
        assert_eq!(format.parse_real("-7.D2"), Some(-700.0));
        assert_eq!(format.parse_real("x"), None);
    }
}
