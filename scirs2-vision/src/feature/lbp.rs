//! Local Binary Patterns (LBP) for texture analysis
//!
//! LBP is a powerful feature for texture classification that labels the pixels
//! of an image by thresholding the neighborhood of each pixel and considers
//! the result as a binary number.

use crate::error::{Result, VisionError};
use image::{DynamicImage, GrayImage, ImageBuffer, Luma};
use scirs2_core::ndarray::Array1;

/// LBP variant types
#[derive(Debug, Clone, Copy)]
pub enum LBPType {
    /// Original LBP with fixed 3x3 neighborhood
    Original,
    /// Extended LBP with configurable radius and points
    Extended {
        /// Radius of the circular pattern
        radius: f32,
        /// Number of sampling points
        points: usize,
    },
    /// Uniform LBP (patterns with at most 2 transitions)
    Uniform {
        /// Radius of the circular pattern
        radius: f32,
        /// Number of sampling points
        points: usize,
    },
    /// Rotation invariant LBP
    RotationInvariant {
        /// Radius of the circular pattern
        radius: f32,
        /// Number of sampling points
        points: usize,
    },
}

/// Compute Local Binary Pattern for an image
///
/// # Arguments
///
/// * `img` - Input grayscale image
/// * `lbptype` - Type of LBP to compute
///
/// # Returns
///
/// * Result containing LBP image
///
/// # Example
///
/// ```rust
/// use scirs2_vision::feature::{lbp, LBPType};
/// use image::DynamicImage;
///
/// # fn main() -> scirs2_vision::error::Result<()> {
/// let img = image::open("examples/input/input.jpg").expect("Operation failed");
/// let lbp_img = lbp(&img, LBPType::Original)?;
/// # Ok(())
/// # }
/// ```
#[allow(dead_code)]
pub fn lbp(img: &DynamicImage, lbptype: LBPType) -> Result<GrayImage> {
    let gray = img.to_luma8();
    let _width_height = gray.dimensions();

    match lbptype {
        LBPType::Original => compute_lbp_original(&gray),
        LBPType::Extended { radius, points } => compute_lbp_extended(&gray, radius, points),
        LBPType::Uniform { radius, points } => compute_lbp_uniform(&gray, radius, points),
        LBPType::RotationInvariant { radius, points } => {
            compute_lbp_rotation_invariant(&gray, radius, points)
        }
    }
}

/// Compute original 3x3 LBP
#[allow(dead_code)]
fn compute_lbp_original(gray: &GrayImage) -> Result<GrayImage> {
    let (width, height) = gray.dimensions();
    let mut lbp_img = ImageBuffer::new(width, height);

    // Define 3x3 neighborhood offsets
    let offsets = [
        (-1, -1),
        (-1, 0),
        (-1, 1),
        (0, 1),
        (1, 1),
        (1, 0),
        (1, -1),
        (0, -1),
    ];

    for y in 1..height - 1 {
        for x in 1..width - 1 {
            let center = gray.get_pixel(x, y)[0];
            let mut pattern = 0u8;

            // Compare with neighbors
            for (i, &(dy, dx)) in offsets.iter().enumerate() {
                let ny = (y as i32 + dy) as u32;
                let nx = (x as i32 + dx) as u32;
                let neighbor = gray.get_pixel(nx, ny)[0];

                if neighbor >= center {
                    pattern |= 1 << i;
                }
            }

            lbp_img.put_pixel(x, y, Luma([pattern]));
        }
    }

    // Handle borders by copying original values
    for x in 0..width {
        lbp_img.put_pixel(x, 0, Luma([0]));
        lbp_img.put_pixel(x, height - 1, Luma([0]));
    }
    for y in 0..height {
        lbp_img.put_pixel(0, y, Luma([0]));
        lbp_img.put_pixel(width - 1, y, Luma([0]));
    }

    Ok(lbp_img)
}

/// The LBP codes of all pixels whose circle lies within the image, as (x, y, code)
///
/// Bit i of a code is set if sampling point i is not darker than the pixel.
fn circular_codes(
    gray: &GrayImage,
    radius: f32,
    points: usize,
) -> Result<impl Iterator<Item = (u32, u32, u32)> + '_> {
    if !(radius.is_finite() && radius > 0.0) {
        return Err(VisionError::InvalidParameter(format!(
            "LBP radius must be positive, got {radius}"
        )));
    }
    if !(1..=32).contains(&points) {
        return Err(VisionError::InvalidParameter(format!(
            "LBP needs 1 to 32 sampling points, got {points}"
        )));
    }

    let (width, height) = gray.dimensions();
    let neighbors = compute_circular_neighbors(radius, points);
    let border = radius.ceil() as u32;
    let rows = border..height.saturating_sub(border);
    let columns = border..width.saturating_sub(border);

    Ok(rows.flat_map(move |y| {
        let neighbors = neighbors.clone();
        columns.clone().map(move |x| {
            let center = f32::from(gray.get_pixel(x, y)[0]);
            let code = neighbors
                .iter()
                .enumerate()
                .filter(|(_, &(dy, dx))| {
                    bilinear_interpolate(gray, x as f32 + dx, y as f32 + dy) >= center
                })
                .fold(0u32, |code, (i, _)| code | 1 << i);
            (x, y, code)
        })
    }))
}

/// Compute extended LBP with circular neighborhood
#[allow(dead_code)]
fn compute_lbp_extended(gray: &GrayImage, radius: f32, points: usize) -> Result<GrayImage> {
    let mut lbp_img = ImageBuffer::new(gray.width(), gray.height());
    for (x, y, code) in circular_codes(gray, radius, points)? {
        // For more than 8 points, use modulo to fit in u8
        lbp_img.put_pixel(x, y, Luma([(code % 256) as u8]));
    }
    Ok(lbp_img)
}

/// Compute uniform LBP (patterns with at most 2 transitions)
#[allow(dead_code)]
fn compute_lbp_uniform(gray: &GrayImage, radius: f32, points: usize) -> Result<GrayImage> {
    let mut lbp_img = ImageBuffer::new(gray.width(), gray.height());
    let codes = circular_codes(gray, radius, points)?;
    let labels = UniformLabels::new(points);
    if labels.len() > 256 {
        return Err(VisionError::InvalidParameter(format!(
            "uniform LBP with {points} points has {} labels, more than an 8-bit image can hold; \
             use at most 16 points, or multi_scale_lbp for the histogram",
            labels.len()
        )));
    }
    for (x, y, code) in codes {
        lbp_img.put_pixel(x, y, Luma([labels.label(code) as u8]));
    }
    Ok(lbp_img)
}

/// Compute rotation invariant LBP
#[allow(dead_code)]
fn compute_lbp_rotation_invariant(
    gray: &GrayImage,
    radius: f32,
    points: usize,
) -> Result<GrayImage> {
    let mut lbp_img = ImageBuffer::new(gray.width(), gray.height());
    for (x, y, code) in circular_codes(gray, radius, points)? {
        // For more than 8 points, use modulo to fit in u8
        let value = find_min_rotation(code, points) % 256;
        lbp_img.put_pixel(x, y, Luma([value as u8]));
    }
    Ok(lbp_img)
}

/// Compute circular neighbor positions
#[allow(dead_code)]
fn compute_circular_neighbors(radius: f32, points: usize) -> Vec<(f32, f32)> {
    let mut neighbors = Vec::with_capacity(points);

    for i in 0..points {
        let angle = 2.0 * std::f32::consts::PI * i as f32 / points as f32;
        let dy = -radius * angle.cos();
        let dx = radius * angle.sin();
        neighbors.push((dy, dx));
    }

    neighbors
}

/// Bilinear interpolation for sub-pixel sampling
#[allow(dead_code)]
fn bilinear_interpolate(img: &GrayImage, x: f32, y: f32) -> f32 {
    let x0 = x.floor() as u32;
    let y0 = y.floor() as u32;
    let x1 = x0 + 1;
    let y1 = y0 + 1;

    let fx = x - x0 as f32;
    let fy = y - y0 as f32;

    let (width, height) = img.dimensions();
    let x1 = x1.min(width - 1);
    let y1 = y1.min(height - 1);

    let v00 = img.get_pixel(x0, y0)[0] as f32;
    let v10 = img.get_pixel(x1, y0)[0] as f32;
    let v01 = img.get_pixel(x0, y1)[0] as f32;
    let v11 = img.get_pixel(x1, y1)[0] as f32;

    // In this form equal grey values give exactly their value, which the comparison needs
    let v0 = v00 + (v10 - v00) * fx;
    let v1 = v01 + (v11 - v01) * fx;

    v0 + (v1 - v0) * fy
}

/// Labels of the codes: the uniform patterns by size from 0, then one label for all others
struct UniformLabels {
    patterns: Vec<u32>,
}

impl UniformLabels {
    fn new(points: usize) -> Self {
        // A uniform pattern is a run of ones somewhere on the circle
        let mut patterns = vec![0, low_bits(points)];
        for ones in 1..points {
            patterns.extend((0..points).map(|n| rotate_pattern(low_bits(ones), n, points)));
        }
        patterns.sort_unstable();
        Self { patterns }
    }

    fn len(&self) -> usize {
        self.patterns.len() + 1
    }

    fn label(&self, code: u32) -> usize {
        self.patterns
            .binary_search(&code)
            .unwrap_or(self.patterns.len())
    }
}

/// The number whose lowest `count` bits are set, for a count from 1 to 32
fn low_bits(count: usize) -> u32 {
    u32::MAX >> (32 - count)
}

/// Check if a pattern is uniform (at most 2 transitions)
#[allow(dead_code)]
fn is_uniform_pattern(pattern: u32, points: usize) -> bool {
    let mut transitions = 0;

    for i in 0..points {
        let bit1 = (pattern >> i) & 1;
        let bit2 = (pattern >> ((i + 1) % points)) & 1;

        if bit1 != bit2 {
            transitions += 1;
        }
    }

    transitions <= 2
}

/// Find minimum rotation of a pattern
#[allow(dead_code)]
fn find_min_rotation(pattern: u32, points: usize) -> u32 {
    let mut min_pattern = pattern;

    for i in 1..points {
        let rotated = rotate_pattern(pattern, i, points);
        if rotated < min_pattern {
            min_pattern = rotated;
        }
    }

    min_pattern
}

/// Rotate a pattern by n positions
#[allow(dead_code)]
fn rotate_pattern(pattern: u32, n: usize, points: usize) -> u32 {
    if n == 0 {
        return pattern;
    }
    ((pattern >> n) | (pattern << (points - n))) & low_bits(points)
}

/// Compute LBP histogram for texture analysis
///
/// # Arguments
///
/// * `lbp_img` - LBP image
/// * `nbins` - Number of histogram bins
/// * `normalize` - Whether to normalize the histogram
///
/// # Returns
///
/// * Result containing histogram
#[allow(dead_code)]
pub fn lbp_histogram(lbp_img: &GrayImage, nbins: usize, normalize: bool) -> Result<Array1<f32>> {
    let mut histogram = Array1::zeros(nbins);
    let scale = 256.0 / nbins as f32;

    // Count occurrences
    for pixel in lbp_img.pixels() {
        let bin = (pixel[0] as f32 / scale).floor() as usize;
        let bin = bin.min(nbins - 1);
        histogram[bin] += 1.0;
    }

    // Normalize if requested
    if normalize {
        let sum = histogram.sum();
        if sum > 0.0 {
            histogram /= sum;
        }
    }

    Ok(histogram)
}

/// Compute multi-scale LBP features
///
/// Each scale contributes the normalized histogram of its uniform patterns: for P points
/// P(P - 1) + 2 uniform patterns and one bin for all others. Pixels whose circle leaves the
/// image are not counted.
///
/// # Arguments
///
/// * `img` - Input image
/// * `scales` - List of (radius, points) pairs, with up to 32 points
///
/// # Returns
///
/// * Result containing concatenated histogram features
#[allow(dead_code)]
pub fn multi_scale_lbp(img: &DynamicImage, scales: &[(f32, usize)]) -> Result<Array1<f32>> {
    let gray = img.to_luma8();
    let mut features = Vec::new();

    for &(radius, points) in scales {
        let codes = circular_codes(&gray, radius, points)?;
        let labels = UniformLabels::new(points);
        let mut counts = vec![0usize; labels.len()];
        for (_, _, code) in codes {
            counts[labels.label(code)] += 1;
        }
        let total = counts.iter().sum::<usize>().max(1) as f32;
        features.extend(counts.iter().map(|&count| count as f32 / total));
    }

    Ok(Array1::from_vec(features))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_lbp_original() {
        let img = DynamicImage::new_luma8(10, 10);
        let result = lbp(&img, LBPType::Original);
        assert!(result.is_ok());

        let lbp_img = result.expect("Operation failed");
        assert_eq!(lbp_img.dimensions(), (10, 10));
    }

    #[test]
    fn test_lbp_extended() {
        let img = DynamicImage::new_luma8(20, 20);
        let result = lbp(
            &img,
            LBPType::Extended {
                radius: 1.5,
                points: 8,
            },
        );
        assert!(result.is_ok());
    }

    #[test]
    fn test_uniform_pattern() {
        assert!(is_uniform_pattern(0b00000000, 8)); // All zeros
        assert!(is_uniform_pattern(0b11111111, 8)); // All ones
        assert!(is_uniform_pattern(0b00000111, 8)); // One transition region
        assert!(is_uniform_pattern(0b00111000, 8)); // Two transitions
        assert!(!is_uniform_pattern(0b01010101, 8)); // Many transitions
    }

    #[test]
    fn test_rotation_invariant() {
        assert_eq!(find_min_rotation(0b00001111, 8), 0b00001111);
        assert_eq!(find_min_rotation(0b11110000, 8), 0b00001111);
        assert_eq!(find_min_rotation(0b00111100, 8), 0b00001111);
    }

    #[test]
    fn test_lbp_histogram() {
        let mut img = GrayImage::new(10, 10);
        // Fill with some pattern values
        for (i, pixel) in img.pixels_mut().enumerate() {
            *pixel = Luma([(i % 256) as u8]);
        }

        let hist = lbp_histogram(&img, 16, true).expect("Operation failed");
        assert_eq!(hist.len(), 16);
        assert!((hist.sum() - 1.0).abs() < 1e-6); // Should sum to 1 when normalized
    }

    #[test]
    fn uniform_labels_are_distinct() {
        for points in [1, 2, 4, 8, 11, 16] {
            let labels = UniformLabels::new(points);
            let mut next = 0;
            for code in 0..1u32 << points {
                if is_uniform_pattern(code, points) {
                    assert_eq!(labels.label(code), next, "{code:b} of {points}");
                    next += 1;
                } else {
                    assert_eq!(labels.label(code), labels.len() - 1);
                }
            }
            assert_eq!(labels.len(), next + 1);
        }
        assert_eq!(UniformLabels::new(24).len(), 24 * 23 + 3);
        assert_eq!(UniformLabels::new(32).len(), 32 * 31 + 3);
    }

    fn texture() -> DynamicImage {
        DynamicImage::ImageLuma8(GrayImage::from_fn(40, 30, |x, y| {
            Luma([((x * x * 7 + y * 31 + x * y * 3) % 256) as u8])
        }))
    }

    #[test]
    fn uniform_lbp_with_many_points() {
        let uniform = |points| {
            lbp(
                &texture(),
                LBPType::Uniform {
                    radius: 3.0,
                    points,
                },
            )
        };
        assert!(uniform(16).is_ok());
        for points in [0, 17, 24, 32, 33] {
            assert!(uniform(points).is_err(), "{points} points");
        }

        let scales = [(1.0, 8), (2.0, 16), (3.0, 24), (3.0, 32)];
        let features = multi_scale_lbp(&texture(), &scales).expect("multi_scale_lbp");
        assert_eq!(features.len(), 59 + 243 + 555 + 995);
        assert!((features.sum() - 4.0).abs() < 1e-4);
        assert!(features.iter().filter(|&&f| f > 0.0).count() > 20);
    }

    /// A pixel is not darker than its equal neighbours: every code of an even image is all ones
    #[test]
    fn even_image_has_one_pattern() {
        let img = DynamicImage::ImageLuma8(GrayImage::from_pixel(30, 30, Luma([77])));
        let features = multi_scale_lbp(&img, &[(3.0, 24)]).expect("multi_scale_lbp");
        // The last uniform pattern
        assert_eq!(features[24 * 23 + 1], 1.0);
    }

    #[test]
    fn image_smaller_than_the_circle() {
        let img = DynamicImage::new_luma8(3, 3);
        for lbptype in [
            LBPType::Extended {
                radius: 2.0,
                points: 8,
            },
            LBPType::Uniform {
                radius: 2.0,
                points: 8,
            },
            LBPType::RotationInvariant {
                radius: 2.0,
                points: 32,
            },
        ] {
            let result = lbp(&img, lbptype).expect("lbp");
            assert!(result.pixels().all(|p| p[0] == 0));
        }
    }
}
