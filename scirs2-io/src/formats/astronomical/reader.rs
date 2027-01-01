//! Locating the HDUs of a FITS file and reading its images

use super::header::{Continuation, FitsHeader, BLOCK_SIZE};
use super::numeric::{FitsDataType, FitsNumeric, PixelTransform, Scaling};
use super::source::Scanner;
use super::tiles;
use crate::error::{IoError, Result};
use scirs2_core::ndarray::{Array2, ShapeBuilder};
use std::path::Path;
use std::sync::Arc;

/// Limit for the headers of one file together. Real headers have some hundred
/// cards; the limit keeps a gzip bomb of blank cards from filling the memory.
const MAX_HEADER_BYTES: u64 = 64 * 1024 * 1024;

/// FITS file structure
///
/// Files may be compressed with gzip (`.fits.gz`); this is detected from the
/// content. Their data are kept decompressed in memory, whereas a plain file is
/// read on demand.
pub struct FitsFile {
    hdus: Vec<HDU>,
}

/// Header Data Unit
#[derive(Debug, Clone)]
pub struct HDU {
    /// HDU type
    pub hdu_type: HDUType,
    /// Header cards
    pub header: FitsHeader,
    /// Data offset in file (in the decompressed content for `.fits.gz`)
    pub data_offset: u64,
    /// Data size in bytes, including the heap of a table, without padding
    pub data_size: usize,
}

/// HDU types
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum HDUType {
    /// Primary HDU (must be first)
    Primary,
    /// Image extension
    Image,
    /// ASCII table extension
    AsciiTable,
    /// Binary table extension
    BinaryTable,
}

impl HDU {
    /// Read the data unit
    pub(super) fn read_data(&self) -> Result<Vec<u8>> {
        self.header.origin()?.read(self.data_offset, self.data_size)
    }

    /// Whether this is an image stored as a table of compressed tiles
    pub(super) fn is_compressed_image(&self) -> bool {
        self.hdu_type == HDUType::BinaryTable && self.header.get_bool("ZIMAGE").unwrap_or(false)
    }

    fn is_image(&self) -> bool {
        match self.hdu_type {
            HDUType::Primary => !is_random_groups(&self.header),
            // `HDUType` has no variant for other conforming extensions; they
            // are listed as `Image` but their layout is unknown.
            HDUType::Image => matches!(
                self.header.get_string("XTENSION").as_deref(),
                Ok("IMAGE" | "IUEIMAGE")
            ),
            _ => false,
        }
    }
}

impl FitsFile {
    /// Open a FITS file
    ///
    /// All headers are read. A header without `END`, or one that announces more
    /// data than the file has, is an error. Anything behind the last HDU that is
    /// not an extension is ignored.
    pub fn open<P: AsRef<Path>>(path: P) -> Result<Self> {
        let mut scanner = Scanner::open(path.as_ref())?;
        let mut hdus: Vec<HDU> = Vec::new();
        let mut offset = 0u64;
        let mut header_bytes = 0u64;

        while let Some(header) = read_header(&mut scanner, offset, hdus.is_empty())? {
            let (header, header_size) = header;
            header_bytes += header_size;
            if header_bytes > MAX_HEADER_BYTES {
                return Err(header_limit());
            }

            let hdu_type = hdu_type(&header, hdus.is_empty())?;
            let data_offset = offset + header_size;
            let too_large = || {
                IoError::ParseError(format!(
                    "The header of HDU {} announces more data than the file has",
                    hdus.len()
                ))
            };
            let size = data_size(&header, hdu_type)?;
            let end = data_offset.checked_add(size).ok_or_else(too_large)?;
            let data_size = usize::try_from(size).map_err(|_| too_large())?;
            if !scanner.reaches(end)? {
                return Err(too_large());
            }

            hdus.push(HDU {
                hdu_type,
                header,
                data_offset,
                data_size,
            });
            match end.checked_next_multiple_of(BLOCK_SIZE as u64) {
                Some(next) => offset = next,
                None => break,
            }
        }

        let source = Arc::new(scanner.into_source());
        for hdu in &mut hdus {
            hdu.header.set_origin(Arc::clone(&source));
        }
        Ok(Self { hdus })
    }

    /// Get primary header
    pub fn primaryheader(&self) -> &FitsHeader {
        &self.hdus[0].header
    }

    /// Get number of HDUs
    pub fn hdu_count(&self) -> usize {
        self.hdus.len()
    }

    /// Get HDU by index
    pub fn gethdu(&self, index: usize) -> Result<&HDU> {
        self.hdus
            .get(index)
            .ok_or_else(|| IoError::ParseError(format!("HDU index {index} out of range")))
    }

    /// Read primary image as 2D array
    ///
    /// See [`FitsFile::readhdu_image`] for the axis order and the conversion of
    /// the pixels. If the primary HDU has no data, as in files with
    /// tile-compressed images, use `readhdu_image` with the index of the
    /// extension.
    pub fn read_image<T: FitsNumeric>(&self) -> Result<Array2<T>> {
        self.readhdu_image(0)
    }

    /// Read image from specific HDU
    ///
    /// The array has the shape `(NAXIS1, NAXIS2)` and is indexed `[x, y]`, that
    /// is, `image[[x, y]]` is the pixel with the FITS coordinates
    /// `(x + 1, y + 1)`. This is the transpose of the array NumPy-based tools
    /// such as astropy show for the same file. Axes beyond the second must have
    /// length 1.
    ///
    /// The values are physical values, i.e. `BSCALE` and `BZERO` have been
    /// applied. Pixels equal to `BLANK` are NaN for floating-point `T`; see
    /// [`FitsNumeric`] for integer types. Tile-compressed images (`ZIMAGE`) are
    /// decompressed.
    pub fn readhdu_image<T: FitsNumeric>(&self, hduindex: usize) -> Result<Array2<T>> {
        let hdu = self.gethdu(hduindex)?;
        let (shape, pixels) = if hdu.is_compressed_image() {
            tiles::read_compressed_image(hdu)?
        } else if hdu.is_image() {
            let shape = image_shape(&hdu.header, "NAXIS")?;
            let datatype = FitsDataType::from_header(&hdu.header, "BITPIX")?;
            let data = hdu.read_data()?;
            let transform = pixel_transform(&hdu.header, datatype)?;
            // An extension may have further data (PCOUNT) behind the image.
            let pixels = shape
                .0
                .checked_mul(shape.1)
                .and_then(|pixels| pixels.checked_mul(datatype.byte_size()))
                .and_then(|size| data.get(..size))
                .ok_or_else(|| {
                    IoError::ParseError(format!("HDU {hduindex} has less data than announced"))
                })?;
            (shape, transform.decode(pixels, datatype)?)
        } else {
            return Err(IoError::ParseError(format!(
                "HDU {hduindex} is not an image"
            )));
        };

        // NAXIS1 varies fastest in the file: Fortran order for `[x, y]`.
        Array2::from_shape_vec(shape.f(), pixels)
            .map_err(|e| IoError::ParseError(format!("Failed to create array: {e}")))
    }

    /// Get image dimensions
    ///
    /// These are `NAXIS1`, `NAXIS2`, ..., for a tile-compressed image those of
    /// the image and not of the table it is stored in.
    pub fn image_dimensions(&self, hduindex: usize) -> Result<Vec<usize>> {
        let hdu = self.gethdu(hduindex)?;
        let prefix = if hdu.is_compressed_image() {
            "ZNAXIS"
        } else {
            "NAXIS"
        };
        hdu.header
            .axis_lengths(prefix)?
            .into_iter()
            .map(to_usize)
            .collect()
    }
}

/// `BSCALE`, `BZERO` and `BLANK` of an image; `BLANK` is meaningless for
/// floating-point pixels, which use NaN.
pub(super) fn pixel_transform(
    header: &FitsHeader,
    datatype: FitsDataType,
) -> Result<PixelTransform> {
    let blank = if datatype.is_integer() {
        header.optional_i64("BLANK")?
    } else {
        None
    };
    Ok(PixelTransform {
        scaling: Scaling::from_header(header, "BSCALE", "BZERO")?,
        blank,
    })
}

/// Shape of a two-dimensional image; `prefix` is `NAXIS` or `ZNAXIS`
pub(super) fn image_shape(header: &FitsHeader, prefix: &str) -> Result<(usize, usize)> {
    let axes = header.axis_lengths(prefix)?;
    match axes.as_slice() {
        [x, y, rest @ ..] if rest.iter().all(|&length| length == 1) => {
            Ok((to_usize(*x)?, to_usize(*y)?))
        }
        _ => Err(IoError::ParseError(format!(
            "Expected 2D image, got {}D {axes:?}",
            axes.len()
        ))),
    }
}

pub(super) fn to_usize(value: u64) -> Result<usize> {
    usize::try_from(value).map_err(|_| IoError::ParseError(format!("Size {value} is too large")))
}

fn header_limit() -> IoError {
    IoError::ParseError(format!(
        "The headers of the file exceed {MAX_HEADER_BYTES} bytes"
    ))
}

/// Read the header at `offset` and return it with its size in the file.
/// `None` means that the file has no further HDU.
fn read_header(
    scanner: &mut Scanner,
    offset: u64,
    is_primary: bool,
) -> Result<Option<(FitsHeader, u64)>> {
    let mut header = FitsHeader::new();
    let mut pending = Continuation::default();
    let mut block = [0u8; BLOCK_SIZE];
    let mut size = 0u64;

    loop {
        let start = offset + size;
        let end = start + BLOCK_SIZE as u64;
        if !scanner.reaches(end)? {
            let mut keyword = [0u8; 8];
            if size == 0 && !is_primary {
                if !scanner.reaches(start + 8)? {
                    return Ok(None);
                }
                scanner.read_block(start, &mut keyword)?;
                if &keyword != b"XTENSION" {
                    return Ok(None);
                }
            }
            return Err(IoError::ParseError(
                "The file ends within a header (no END card)".to_string(),
            ));
        }
        scanner.read_block(start, &mut block)?;

        if size == 0 {
            let expected: &[u8] = if is_primary { b"SIMPLE  " } else { b"XTENSION" };
            if !block.starts_with(expected) {
                if is_primary {
                    return Err(IoError::ParseError(
                        "Not a FITS file: the first keyword is not SIMPLE".to_string(),
                    ));
                }
                return Ok(None);
            }
        }

        size += BLOCK_SIZE as u64;
        if header.parse_block(&block, &mut pending) {
            return Ok(Some((header, size)));
        }
        if size > MAX_HEADER_BYTES {
            return Err(header_limit());
        }
    }
}

fn hdu_type(header: &FitsHeader, is_primary: bool) -> Result<HDUType> {
    if is_primary {
        return Ok(HDUType::Primary);
    }
    Ok(match header.get_string("XTENSION")?.as_str() {
        "TABLE" => HDUType::AsciiTable,
        // A3DTABLE is the name BINTABLE had before it was standardized.
        "BINTABLE" | "A3DTABLE" => HDUType::BinaryTable,
        _ => HDUType::Image,
    })
}

fn is_random_groups(header: &FitsHeader) -> bool {
    header.get_bool("GROUPS").unwrap_or(false) && matches!(header.get_i64("NAXIS1"), Ok(0))
}

/// Size of the data unit in bytes (FITS Standard 4.0, equations 1, 2 and 4)
fn data_size(header: &FitsHeader, hdu_type: HDUType) -> Result<u64> {
    let datatype = FitsDataType::from_header(header, "BITPIX")?;
    let axes = header.axis_lengths("NAXIS")?;
    let groups =
        hdu_type == HDUType::Primary && axes.first() == Some(&0) && is_random_groups(header);

    let (parameters, group_count) = if groups || hdu_type != HDUType::Primary {
        (
            header.optional_size("PCOUNT")?.unwrap_or(0),
            header.optional_size("GCOUNT")?.unwrap_or(1),
        )
    } else {
        (0, 1)
    };

    let array_axes = if groups { &axes[1..] } else { &axes[..] };
    let elements = if array_axes.is_empty() || array_axes.contains(&0) {
        Some(0)
    } else {
        array_axes
            .iter()
            .try_fold(1u64, |product, &length| product.checked_mul(length))
    };
    elements
        .and_then(|elements| elements.checked_add(parameters))
        .and_then(|elements| elements.checked_mul(group_count))
        .and_then(|elements| elements.checked_mul(datatype.byte_size() as u64))
        .ok_or_else(|| {
            IoError::ParseError("The data size announced by the header overflows".to_string())
        })
}
