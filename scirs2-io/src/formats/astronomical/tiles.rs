//! Tile-compressed images (FITS Standard 4.0, section 10.1)
//!
//! The image is divided into tiles, and each row of a binary table holds one
//! compressed tile. Floating-point images are usually quantized to integers
//! before the compression, optionally with subtractive dithering.

use super::header::FitsHeader;
use super::numeric::{FitsDataType, FitsNumeric, Number, PixelTransform, Scaling};
use super::reader::{image_shape, pixel_transform, to_usize, HDU};
use super::rice;
use super::source::{gunzip_exact, max_inflated_size};
use super::table::BinaryTable;
use super::votable::VOTableValue;
use crate::error::{IoError, Result};

/// Quantized value of an undefined pixel if the file does not name one
const DEFAULT_NULL: i64 = -2_147_483_648;
/// Quantized value that `SUBTRACTIVE_DITHER_2` reserves for exactly 0.0
const DITHERED_ZERO: i64 = -2_147_483_646;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Algorithm {
    Rice { pixel_size: usize, block: usize },
    Gzip { shuffled: bool },
    Uncompressed,
}

impl Algorithm {
    fn from_header(header: &FitsHeader) -> Result<Self> {
        let name = header.get_string("ZCMPTYPE")?;
        match name.as_str() {
            "RICE_1" | "RICE_ONE" => {
                let pixel_size = parameter(header, "BYTEPIX")?.unwrap_or(4);
                let block = parameter(header, "BLOCKSIZE")?.unwrap_or(32);
                match (pixel_size, block) {
                    (1 | 2 | 4, 16 | 32) => Ok(Algorithm::Rice {
                        pixel_size: pixel_size as usize,
                        block: block as usize,
                    }),
                    _ => Err(IoError::UnsupportedCompressionAlgorithm(format!(
                        "RICE_1 with BYTEPIX = {pixel_size}, BLOCKSIZE = {block}"
                    ))),
                }
            }
            "GZIP_1" => Ok(Algorithm::Gzip { shuffled: false }),
            "GZIP_2" => Ok(Algorithm::Gzip { shuffled: true }),
            "NOCOMPRESS" => Ok(Algorithm::Uncompressed),
            _ => Err(IoError::UnsupportedCompressionAlgorithm(format!(
                "FITS tile compression {name}"
            ))),
        }
    }

    /// Largest number of pixels that `size` compressed bytes can stand for
    fn max_pixels(self, size: usize, pixel_size: usize) -> u64 {
        match self {
            Algorithm::Rice { pixel_size, block } => rice::max_pixels(size, pixel_size, block),
            Algorithm::Gzip { .. } => max_inflated_size(size as u64) / pixel_size as u64,
            Algorithm::Uncompressed => (size / pixel_size) as u64,
        }
    }
}

/// Value of an algorithm parameter given as a `ZNAMEi`/`ZVALi` pair
fn parameter(header: &FitsHeader, name: &str) -> Result<Option<i64>> {
    for index in 1..=999 {
        let Some(candidate) = header.optional_string(&format!("ZNAME{index}"))? else {
            break;
        };
        if candidate == name {
            return header.optional_i64(&format!("ZVAL{index}"));
        }
    }
    Ok(None)
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Dithering {
    None,
    Subtractive { keeps_zero: bool, seed: usize },
}

impl Dithering {
    fn from_header(header: &FitsHeader) -> Result<Self> {
        let method = header.optional_string("ZQUANTIZ")?;
        let keeps_zero = match method.as_deref() {
            None | Some("NO_DITHER" | "NONE") => return Ok(Dithering::None),
            Some("SUBTRACTIVE_DITHER_1") => false,
            Some("SUBTRACTIVE_DITHER_2") => true,
            Some(other) => {
                return Err(IoError::UnsupportedFormat(format!(
                    "FITS quantization method {other}"
                )))
            }
        };
        match header.optional_i64("ZDITHER0")?.unwrap_or(1) {
            seed @ 1..=10000 => Ok(Dithering::Subtractive {
                keeps_zero,
                seed: seed as usize,
            }),
            seed => Err(IoError::ParseError(format!(
                "ZDITHER0 = {seed} is not within 1..=10000"
            ))),
        }
    }
}

/// The random numbers all FITS software has to use for dithering: the "minimal
/// standard" generator of Park & Miller (1988), started with 1
/// (FITS Standard 4.0, appendix I). They are used in single precision; double
/// precision changes the last bit of some pixels compared with astropy.
fn dither_table() -> Vec<f32> {
    const COUNT: usize = 10_000;
    const MULTIPLIER: u64 = 16_807;
    const MODULUS: u64 = 2_147_483_647;
    let mut state = 1u64;
    (0..COUNT)
        .map(|_| {
            state = state * MULTIPLIER % MODULUS;
            (state as f64 / MODULUS as f64) as f32
        })
        .collect()
}

/// Walks through the random numbers in the order prescribed for one tile
struct DitherSequence<'a> {
    table: &'a [f32],
    seed: usize,
    position: usize,
}

impl<'a> DitherSequence<'a> {
    fn new(table: &'a [f32], tile: usize, seed: usize) -> Self {
        let mut sequence = Self {
            table,
            seed: (tile + seed - 1) % table.len(),
            position: 0,
        };
        sequence.restart();
        sequence
    }

    fn restart(&mut self) {
        self.position = (self.table[self.seed] * 500.0) as usize;
    }

    fn next(&mut self) -> f64 {
        let value = f64::from(self.table[self.position]);
        self.position += 1;
        if self.position == self.table.len() {
            self.seed = (self.seed + 1) % self.table.len();
            self.restart();
        }
        value
    }
}

/// A quantity given per tile in a table column, or for all tiles by a keyword
enum PerTile {
    Column(Vec<VOTableValue>),
    Keyword(Option<f64>),
}

impl PerTile {
    fn read(table: &BinaryTable, header: &FitsHeader, name: &str) -> Result<Self> {
        match table.find(name) {
            Some(index) => table.column(index).map(PerTile::Column),
            None => header.optional_f64(name).map(PerTile::Keyword),
        }
    }

    fn get(&self, tile: usize) -> Option<f64> {
        match self {
            PerTile::Keyword(value) => *value,
            PerTile::Column(values) => match values.get(tile) {
                Some(VOTableValue::Integer(value)) => Some(*value as f64),
                Some(VOTableValue::Float(value) | VOTableValue::Double(value)) => Some(*value),
                _ => None,
            },
        }
    }
}

/// How the bytes of one tile are stored
enum TileData<'a> {
    Compressed(&'a [u8]),
    /// Losslessly compressed because the quantization or compression failed
    Gzip(&'a [u8]),
    Raw(&'a [u8]),
}

struct TileDecoder {
    algorithm: Algorithm,
    datatype: FitsDataType,
    transform: PixelTransform,
    dithering: Dithering,
    random: Vec<f32>,
    scale: PerTile,
    zero: PerTile,
    null: PerTile,
}

impl TileDecoder {
    fn new(table: &BinaryTable, header: &FitsHeader) -> Result<Self> {
        let datatype = FitsDataType::from_header(header, "ZBITPIX")?;
        let mut transform = pixel_transform(header, datatype)?;
        if datatype.is_integer() && transform.blank.is_none() {
            transform.blank = header.optional_i64("ZBLANK")?;
        }
        let dithering = Dithering::from_header(header)?;
        Ok(Self {
            algorithm: Algorithm::from_header(header)?,
            datatype,
            transform,
            dithering,
            random: match dithering {
                Dithering::None => Vec::new(),
                Dithering::Subtractive { .. } => dither_table(),
            },
            scale: PerTile::read(table, header, "ZSCALE")?,
            zero: PerTile::read(table, header, "ZZERO")?,
            null: PerTile::read(table, header, "ZBLANK")?,
        })
    }

    /// Scale and zero point of a tile that has been quantized
    fn quantization(&self, tile: usize) -> Option<Scaling> {
        if self.datatype.is_integer() {
            return None;
        }
        Some(Scaling {
            scale: self.scale.get(tile)?,
            zero: self.zero.get(tile)?,
        })
    }

    /// Bytes per pixel in the decompressed tile
    fn stored_pixel_size(&self, tile: usize) -> usize {
        match self.quantization(tile) {
            Some(_) => 4,
            None => self.datatype.byte_size(),
        }
    }

    /// Reject a tile that cannot have `pixels` pixels, without decompressing it
    fn check_size(&self, tile: usize, data: &TileData<'_>, pixels: usize) -> Result<()> {
        let raw_size = self.datatype.byte_size();
        let limit = match data {
            TileData::Compressed(bytes) => self
                .algorithm
                .max_pixels(bytes.len(), self.stored_pixel_size(tile)),
            TileData::Gzip(bytes) => {
                Algorithm::Gzip { shuffled: false }.max_pixels(bytes.len(), raw_size)
            }
            TileData::Raw(bytes) => Algorithm::Uncompressed.max_pixels(bytes.len(), raw_size),
        };
        if pixels as u64 > limit {
            return Err(IoError::DecompressionError(format!(
                "Tile {}: the compressed data are too short for {pixels} pixels",
                tile + 1
            )));
        }
        Ok(())
    }

    fn decode<T: FitsNumeric>(
        &self,
        tile: usize,
        data: &TileData<'_>,
        pixels: usize,
    ) -> Result<Vec<T>> {
        let raw_size = pixels * self.datatype.byte_size();
        let compressed = match data {
            TileData::Raw(bytes) => {
                return self
                    .transform
                    .decode(exact_slice(bytes, raw_size)?, self.datatype)
            }
            TileData::Gzip(bytes) => {
                return self
                    .transform
                    .decode(&gunzip_exact(bytes, raw_size)?, self.datatype)
            }
            TileData::Compressed(bytes) => bytes,
        };

        let quantization = self.quantization(tile);
        let pixel_size = self.stored_pixel_size(tile);
        let bytes = match self.algorithm {
            Algorithm::Rice {
                pixel_size: rice_size,
                block,
            } => {
                let values = rice::decode(compressed, pixels, rice_size, block)?;
                return match quantization {
                    Some(scaling) => self.dequantize(tile, scaling, values.into_iter()),
                    None if self.datatype.is_integer() => values
                        .into_iter()
                        .map(|value| self.transform.integer(value))
                        .collect(),
                    None => Err(IoError::ParseError(
                        "RICE_1 compressed floating-point image without ZSCALE and ZZERO"
                            .to_string(),
                    )),
                };
            }
            Algorithm::Gzip { shuffled } => {
                let bytes = gunzip_exact(compressed, pixels * pixel_size)?;
                if shuffled {
                    unshuffle(&bytes, pixel_size)
                } else {
                    bytes
                }
            }
            Algorithm::Uncompressed => exact_slice(compressed, pixels * pixel_size)?.to_vec(),
        };

        match quantization {
            Some(scaling) => {
                let values = bytes
                    .as_chunks()
                    .0
                    .iter()
                    .map(|&pixel| i64::from(i32::from_be_bytes(pixel)));
                self.dequantize(tile, scaling, values)
            }
            None => self.transform.decode(&bytes, self.datatype),
        }
    }

    /// Restore quantized floating-point pixels (section 10.2)
    fn dequantize<T: FitsNumeric>(
        &self,
        tile: usize,
        scaling: Scaling,
        values: impl Iterator<Item = i64>,
    ) -> Result<Vec<T>> {
        let null = self
            .null
            .get(tile)
            .map_or(DEFAULT_NULL, |value| value as i64);
        let (mut sequence, keeps_zero) = match self.dithering {
            Dithering::None => (None, false),
            Dithering::Subtractive { keeps_zero, seed } => (
                Some(DitherSequence::new(&self.random, tile, seed)),
                keeps_zero,
            ),
        };
        values
            .map(|value| {
                // The sequence advances for undefined pixels, too.
                let offset = sequence.as_mut().map_or(0.0, |s| 0.5 - s.next());
                let restored = if value == null {
                    f64::NAN
                } else if keeps_zero && value == DITHERED_ZERO {
                    0.0
                } else {
                    (value as f64 + offset) * scaling.scale + scaling.zero
                };
                // The pixels of the original image had this precision.
                let restored = match self.datatype {
                    FitsDataType::Float32 => f64::from(restored as f32),
                    _ => restored,
                };
                Number::Real(self.transform.scaling.apply(restored)).convert()
            })
            .collect()
    }
}

fn exact_slice(bytes: &[u8], expected: usize) -> Result<&[u8]> {
    if bytes.len() == expected {
        Ok(bytes)
    } else {
        Err(IoError::ParseError(format!(
            "Expected {expected} bytes of tile data, got {}",
            bytes.len()
        )))
    }
}

/// Undo the byte shuffling of `GZIP_2`, which stores the most significant bytes
/// of all pixels first, then the next significant ones and so on
fn unshuffle(bytes: &[u8], pixel_size: usize) -> Vec<u8> {
    let pixels = bytes.len() / pixel_size;
    (0..pixels)
        .flat_map(|pixel| (0..pixel_size).map(move |byte| bytes[byte * pixels + pixel]))
        .collect()
}

/// Division of a two-dimensional image into tiles
struct TileGrid {
    shape: (usize, usize),
    tile: (usize, usize),
    columns: usize,
    count: usize,
}

impl TileGrid {
    fn from_header(header: &FitsHeader) -> Result<Self> {
        let shape = image_shape(header, "ZNAXIS")?;
        // By default each image row is a tile.
        let tile_length = |axis: usize, default: usize| -> Result<usize> {
            match header.optional_size(&format!("ZTILE{axis}"))? {
                None => Ok(default.max(1)),
                Some(0) => Err(IoError::ParseError(format!("ZTILE{axis} must be positive"))),
                Some(length) => to_usize(length),
            }
        };
        let tile = (tile_length(1, shape.0)?, tile_length(2, 1)?);
        let columns = shape.0.div_ceil(tile.0);
        let count = columns
            .checked_mul(shape.1.div_ceil(tile.1))
            .ok_or_else(|| IoError::ParseError("Too many image tiles".to_string()))?;
        Ok(Self {
            shape,
            tile,
            columns,
            count,
        })
    }

    /// Position (0-based) and size of a tile; tiles at the border are smaller
    fn bounds(&self, index: usize) -> ((usize, usize), (usize, usize)) {
        let start = (
            index % self.columns * self.tile.0,
            index / self.columns * self.tile.1,
        );
        let size = (
            self.tile.0.min(self.shape.0 - start.0),
            self.tile.1.min(self.shape.1 - start.1),
        );
        (start, size)
    }

    fn pixel_count(&self, index: usize) -> Result<usize> {
        let (_, size) = self.bounds(index);
        size.0
            .checked_mul(size.1)
            .filter(|&pixels| pixels <= isize::MAX as usize / 16)
            .ok_or_else(|| IoError::ParseError("Image tile is too large".to_string()))
    }
}

fn nonempty<'a>(column: &Option<Vec<&'a [u8]>>, tile: usize) -> Option<&'a [u8]> {
    let bytes = *column.as_ref()?.get(tile)?;
    (!bytes.is_empty()).then_some(bytes)
}

/// Decompress an image. Returns its shape and the pixels, `ZNAXIS1` varying fastest.
pub(super) fn read_compressed_image<T: FitsNumeric>(hdu: &HDU) -> Result<((usize, usize), Vec<T>)> {
    let header = &hdu.header;
    let grid = TileGrid::from_header(header)?;
    let table = BinaryTable::read(hdu)?;
    if table.row_count() != grid.count {
        return Err(IoError::ParseError(format!(
            "The compressed image needs {} tiles, but the table has {} rows",
            grid.count,
            table.row_count()
        )));
    }
    let decoder = TileDecoder::new(&table, header)?;

    let tile_column = |name: &str| -> Result<Option<Vec<&[u8]>>> {
        match table.find(name) {
            Some(index) => table.heap_bytes(index),
            None => Ok(None),
        }
    };
    let compressed = tile_column("COMPRESSED_DATA")?;
    let gzipped = tile_column("GZIP_COMPRESSED_DATA")?;
    let raw = tile_column("UNCOMPRESSED_DATA")?;
    let tiles = (0..grid.count)
        .map(|index| {
            let data = if let Some(bytes) = nonempty(&compressed, index) {
                TileData::Compressed(bytes)
            } else if let Some(bytes) = nonempty(&gzipped, index) {
                TileData::Gzip(bytes)
            } else if let Some(bytes) = nonempty(&raw, index) {
                TileData::Raw(bytes)
            } else {
                return Err(IoError::ParseError(format!(
                    "Tile {} has no data",
                    index + 1
                )));
            };
            // All tiles are checked before the image is allocated, so that a
            // header cannot announce an image that the file does not support.
            let pixels = grid.pixel_count(index)?;
            decoder.check_size(index, &data, pixels)?;
            Ok((data, pixels))
        })
        .collect::<Result<Vec<_>>>()?;

    let total = grid
        .shape
        .0
        .checked_mul(grid.shape.1)
        .ok_or_else(|| IoError::ParseError("Compressed image is too large".to_string()))?;
    let mut image = vec![T::default(); total];
    for (index, (data, pixels)) in tiles.iter().enumerate() {
        let decoded: Vec<T> = decoder.decode(index, data, *pixels)?;
        let ((x, y), (width, _)) = grid.bounds(index);
        for (line, values) in decoded.chunks_exact(width).enumerate() {
            let start = (y + line) * grid.shape.0 + x;
            image[start..start + width].clone_from_slice(values);
        }
    }
    Ok((grid.shape, image))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn dither_generator_matches_the_published_check_value() {
        let table = dither_table();
        assert_eq!(table.len(), 10_000);
        assert_eq!(table[0], (16_807.0 / 2_147_483_647.0_f64) as f32);
        // Park & Miller (1988): the 10000th number after the seed 1.
        assert_eq!(table[9_999], (1_043_618_065.0 / 2_147_483_647.0_f64) as f32);
    }

    #[test]
    fn dither_sequence_restarts_behind_the_last_number() {
        let table = dither_table();
        let mut sequence = DitherSequence::new(&table, 3, 9_998);
        assert_eq!(sequence.seed, 0);
        for _ in 0..10_000 - sequence.position {
            sequence.next();
        }
        assert_eq!(sequence.seed, 1);
        assert_eq!(sequence.position, (table[1] * 500.0) as usize);
    }

    #[test]
    fn unshuffle_restores_the_byte_order() {
        assert_eq!(unshuffle(&[1, 3, 5, 2, 4, 6], 2), [1, 2, 3, 4, 5, 6]);
    }
}
