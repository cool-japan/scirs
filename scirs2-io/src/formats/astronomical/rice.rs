//! Rice decompression as defined for `RICE_1` (FITS Standard 4.0, section
//! 10.4.1; Rice, Yeh & Miller 1993; Pence, Seaman & White 2009)
//!
//! A tile starts with its first pixel, uncompressed. The differences of
//! consecutive pixels follow in blocks. Each block starts with a code:
//! 0 says that all differences are zero; the largest code says that the
//! differences are stored verbatim; any other code `k + 1` says that each
//! difference is split into `k` low bits, stored verbatim, and the remaining
//! high bits, stored as that many 0 bits followed by a 1 bit. The sign of a
//! difference `d` is folded into its lowest bit: `2 d` for `d >= 0` and
//! `-2 d - 1` otherwise.

use crate::error::{IoError, Result};

/// Number of bits of the block code, and the code for verbatim differences
fn block_code(pixel_size: usize) -> (u32, u32) {
    match pixel_size {
        1 => (3, 7),
        2 => (4, 15),
        _ => (5, 26),
    }
}

/// Largest number of pixels that `size` bytes can represent
pub(super) fn max_pixels(size: usize, pixel_size: usize, block: usize) -> u64 {
    let (code_bits, _) = block_code(pixel_size);
    (size as u64).saturating_mul(8) / u64::from(code_bits) * block as u64
}

struct BitReader<'a> {
    bytes: &'a [u8],
    next_byte: usize,
    /// Bits that have been read from `bytes` but not consumed, right-aligned
    buffer: u64,
    available: u32,
}

impl BitReader<'_> {
    fn refill(&mut self) {
        while self.available <= 56 {
            let Some(&byte) = self.bytes.get(self.next_byte) else {
                break;
            };
            self.buffer = self.buffer << 8 | u64::from(byte);
            self.available += 8;
            self.next_byte += 1;
        }
    }

    /// Read up to 32 bits
    fn bits(&mut self, count: u32) -> Result<u32> {
        if count == 0 {
            return Ok(0);
        }
        if self.available < count {
            self.refill();
            if self.available < count {
                return Err(truncated());
            }
        }
        self.available -= count;
        let value = self.buffer >> self.available;
        self.buffer &= (1 << self.available) - 1;
        Ok(value as u32)
    }

    /// Count the 0 bits in front of the next 1 bit and consume all of them
    fn unary(&mut self) -> Result<u64> {
        let mut zeros = 0;
        while self.buffer == 0 {
            zeros += u64::from(self.available);
            self.available = 0;
            self.refill();
            if self.available == 0 {
                return Err(truncated());
            }
        }
        let top = 63 - self.buffer.leading_zeros();
        zeros += u64::from(self.available - 1 - top);
        self.available = top;
        self.buffer &= (1 << top) - 1;
        Ok(zeros)
    }
}

fn truncated() -> IoError {
    IoError::DecompressionError("The RICE_1 data end prematurely".to_string())
}

/// Decode `pixels` integers of `pixel_size` (1, 2 or 4) bytes. The caller has
/// compared `pixels` with [`max_pixels`]. One-byte pixels are unsigned, like
/// `BITPIX = 8`.
pub(super) fn decode(
    bytes: &[u8],
    pixels: usize,
    pixel_size: usize,
    block: usize,
) -> Result<Vec<i64>> {
    let (code_bits, verbatim) = block_code(pixel_size);
    let pixel_bits = 8 * pixel_size as u32;
    let mut reader = BitReader {
        bytes,
        next_byte: 0,
        buffer: 0,
        available: 0,
    };
    let mut values = Vec::with_capacity(pixels);
    let mut last = reader.bits(pixel_bits)?;

    while values.len() < pixels {
        let count = block.min(pixels - values.len());
        let code = reader.bits(code_bits)?;
        if code > verbatim {
            return Err(IoError::DecompressionError(format!(
                "Invalid block code {code} in RICE_1 data"
            )));
        }
        for _ in 0..count {
            let folded = if code == 0 {
                0
            } else if code == verbatim {
                reader.bits(pixel_bits)?
            } else {
                let low_bits = code - 1;
                let high = reader.unary()?;
                // Differences are computed modulo the pixel size, so nothing
                // valid is lost by the truncation to 32 bits.
                (high << low_bits) as u32 | reader.bits(low_bits)?
            };
            let difference = (folded >> 1) ^ (folded & 1).wrapping_neg();
            last = last.wrapping_add(difference);
            values.push(match pixel_size {
                1 => i64::from(last as u8),
                2 => i64::from(last as i16),
                _ => i64::from(last as i32),
            });
        }
    }
    Ok(values)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Pack a string of 0 and 1 (blanks are ignored) into bytes
    fn pack(bits: &str) -> Vec<u8> {
        let bits: Vec<u8> = bits.bytes().filter(|b| *b != b' ').collect();
        bits.chunks(8)
            .map(|chunk| {
                (0..8).fold(0, |byte, i| {
                    byte << 1 | u8::from(chunk.get(i) == Some(&b'1'))
                })
            })
            .collect()
    }

    #[test]
    fn split_codes() {
        // First pixel 100, k = 1, differences 0, +1, -1, +3, -4 folded to
        // 0, 2, 1, 6, 7.
        let bytes = pack("0000000001100100 0010 1 0  01 0  1 1  0001 0  0001 1");
        assert_eq!(
            decode(&bytes, 5, 2, 32).expect("decode"),
            [100, 101, 100, 103, 99]
        );
    }

    #[test]
    fn constant_and_verbatim_blocks() {
        // 16 equal pixels, then a verbatim block with the folded differences
        // 255 (-128) and 1 (-1): 200 - 128 = 72, 71.
        let bytes = pack("11001000 000 111 11111111 00000001");
        let mut expected = vec![200i64; 16];
        expected.extend([72, 71]);
        assert_eq!(decode(&bytes, 18, 1, 16).expect("decode"), expected);
    }

    #[test]
    fn long_runs_of_zero_bits() {
        // k = 0 and a difference of +100, folded to 200 zeros and a one.
        let bits = format!("{:032b} 00001 {}1", 7, "0".repeat(200));
        assert_eq!(decode(&pack(&bits), 1, 4, 32).expect("decode"), [107]);
    }

    #[test]
    fn invalid_data_are_errors() {
        assert!(decode(&[], 1, 4, 32).is_err());
        assert!(decode(&[0, 0, 0, 1], 1, 4, 32).is_err());
        assert!(decode(&pack(&format!("{:032b} 11111", 7)), 1, 4, 32).is_err());
        let zeros = pack(&format!("{:032b} 00001 {}", 7, "0".repeat(300)));
        assert!(decode(&zeros, 1, 4, 32).is_err());
    }
}
