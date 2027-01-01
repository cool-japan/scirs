//! Random access to the bytes of a FITS file, plain or gzip-compressed

use crate::error::{IoError, Result};
use oxiarc_deflate::InflateReader;
use std::fmt;
use std::fs::File;
use std::io::{BufReader, Read, Seek, SeekFrom};
use std::path::{Path, PathBuf};

/// DEFLATE cannot expand its input by more than this factor: the longest match
/// is 258 bytes and takes at least two bits (RFC 1951).
const MAX_DEFLATE_RATIO: u64 = 1032;

/// Upper bound for the number of bytes `compressed` bytes of DEFLATE can yield
pub(super) fn max_inflated_size(compressed: u64) -> u64 {
    compressed.saturating_mul(MAX_DEFLATE_RATIO)
}

/// Where the data of an opened file come from
pub(super) enum DataSource {
    /// Uncompressed file, read on demand
    Plain { path: PathBuf, length: u64 },
    /// Decompressed content of a `.fits.gz` file
    Inflated(Vec<u8>),
}

impl fmt::Debug for DataSource {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            DataSource::Plain { path, length } => f
                .debug_struct("Plain")
                .field("path", path)
                .field("length", length)
                .finish(),
            DataSource::Inflated(data) => f.debug_tuple("Inflated").field(&data.len()).finish(),
        }
    }
}

impl DataSource {
    /// Read `length` bytes at `offset`. The range is compared with the size of
    /// the source before memory is allocated.
    pub(super) fn read(&self, offset: u64, length: usize) -> Result<Vec<u8>> {
        let end = offset.checked_add(length as u64);
        if end.is_none_or(|end| end > self.length()) {
            return Err(IoError::ParseError(format!(
                "{length} bytes at offset {offset} are outside of the file ({} bytes)",
                self.length()
            )));
        }
        match self {
            DataSource::Plain { path, .. } => {
                let mut file = open_file(path)?;
                file.seek(SeekFrom::Start(offset))?;
                let mut data = vec![0; length];
                file.read_exact(&mut data)?;
                Ok(data)
            }
            DataSource::Inflated(content) => {
                let start = offset as usize;
                Ok(content[start..start + length].to_vec())
            }
        }
    }

    fn length(&self) -> u64 {
        match self {
            DataSource::Plain { length, .. } => *length,
            DataSource::Inflated(data) => data.len() as u64,
        }
    }
}

fn open_file(path: &Path) -> Result<File> {
    File::open(path).map_err(|error| match error.kind() {
        std::io::ErrorKind::NotFound => IoError::FileNotFound(path.display().to_string()),
        _ => IoError::Io(error),
    })
}

/// Sequential access while the HDUs of a file are being located
///
/// A gzip stream is decompressed only as far as the headers read up to now
/// announce data.
pub(super) enum Scanner {
    Plain {
        file: BufReader<File>,
        path: PathBuf,
        length: u64,
    },
    Gzip {
        reader: Box<InflateReader<BufReader<File>>>,
        content: Vec<u8>,
        limit: u64,
    },
}

impl Scanner {
    pub(super) fn open(path: &Path) -> Result<Self> {
        let mut file = open_file(path)?;
        let length = file.metadata()?.len();

        let mut magic = Vec::with_capacity(2);
        file.by_ref().take(2).read_to_end(&mut magic)?;
        file.seek(SeekFrom::Start(0))?;

        let mut file = BufReader::new(file);
        if magic == [0x1f, 0x8b] {
            let reader = InflateReader::gzip(file)
                .multi_member(true)
                .trailing_policy(oxiarc_deflate::TrailingPolicy::AllowZeros);
            Ok(Scanner::Gzip {
                reader: Box::new(reader),
                content: Vec::new(),
                limit: max_inflated_size(length),
            })
        } else {
            Ok(Scanner::Plain {
                file,
                path: path.to_path_buf(),
                length,
            })
        }
    }

    /// Whether the file has at least `end` bytes
    pub(super) fn reaches(&mut self, end: u64) -> Result<bool> {
        match self {
            Scanner::Plain { length, .. } => Ok(end <= *length),
            Scanner::Gzip {
                reader,
                content,
                limit,
            } => {
                if end > *limit {
                    return Ok(false);
                }
                let missing = end.saturating_sub(content.len() as u64);
                if missing > 0 {
                    reader
                        .take(missing)
                        .read_to_end(content)
                        .map_err(|e| IoError::DecompressionError(format!("Invalid gzip: {e}")))?;
                }
                Ok(content.len() as u64 >= end)
            }
        }
    }

    /// Read a block that is known to exist, see [`Scanner::reaches`]
    pub(super) fn read_block(&mut self, offset: u64, block: &mut [u8]) -> Result<()> {
        match self {
            Scanner::Plain { file, .. } => {
                file.seek(SeekFrom::Start(offset))?;
                file.read_exact(block)?;
            }
            Scanner::Gzip { content, .. } => {
                let start = offset as usize;
                let bytes = content.get(start..start + block.len()).ok_or_else(|| {
                    IoError::ParseError(format!("Offset {offset} is outside of the file"))
                })?;
                block.copy_from_slice(bytes);
            }
        }
        Ok(())
    }

    pub(super) fn into_source(self) -> DataSource {
        match self {
            Scanner::Plain { path, length, .. } => DataSource::Plain { path, length },
            Scanner::Gzip { content, .. } => DataSource::Inflated(content),
        }
    }
}

/// Decompress a gzip stream that must hold exactly `expected` bytes
pub(super) fn gunzip_exact(compressed: &[u8], expected: usize) -> Result<Vec<u8>> {
    if expected as u64 > max_inflated_size(compressed.len() as u64) {
        return Err(IoError::DecompressionError(format!(
            "{} bytes of gzip data cannot hold {expected} bytes",
            compressed.len()
        )));
    }
    let mut data = Vec::with_capacity(expected);
    InflateReader::gzip(compressed)
        .multi_member(true)
        .trailing_policy(oxiarc_deflate::TrailingPolicy::AllowZeros)
        .take((expected as u64).saturating_add(1))
        .read_to_end(&mut data)
        .map_err(|e| IoError::DecompressionError(format!("Invalid gzip data: {e}")))?;
    if data.len() != expected {
        return Err(IoError::DecompressionError(format!(
            "Expected {expected} bytes of decompressed data, got {}",
            data.len()
        )));
    }
    Ok(data)
}
