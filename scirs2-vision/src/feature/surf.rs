//! SURF (Speeded Up Robust Features) feature detector and descriptor
//!
//! This module implements the SURF algorithm, which is a fast and robust
//! scale and rotation-invariant feature detector and descriptor.
//!
//! # References
//!
//! - Bay, H., Tuytelaars, T., & Van Gool, L. (2006). SURF: Speeded up robust features.
//!   In European conference on computer vision (pp. 404-417). Springer, Berlin, Heidelberg.

use crate::error::{Result, VisionError};
use image::{DynamicImage, GrayImage};
use scirs2_core::ndarray::{Array2, Array3};
use std::f32::consts::PI;

/// SURF keypoint with position, scale, and orientation
#[derive(Debug, Clone)]
pub struct SurfKeyPoint {
    /// X-coordinate in image
    pub x: f32,
    /// Y-coordinate in image
    pub y: f32,
    /// Scale (size) of the keypoint
    pub scale: f32,
    /// Orientation in radians
    pub orientation: f32,
    /// Hessian response strength
    pub response: f32,
    /// Octave index
    pub octave: usize,
    /// Scale index within octave
    pub scale_index: usize,
}

/// SURF descriptor
#[derive(Debug, Clone)]
pub struct SurfDescriptor {
    /// Associated keypoint
    pub keypoint: SurfKeyPoint,
    /// Descriptor vector (64 or 128 dimensions)
    pub vector: Vec<f32>,
}

/// Configuration for SURF detector
#[derive(Debug, Clone)]
pub struct SurfConfig {
    /// Number of octaves (scale levels groups)
    pub num_octaves: usize,
    /// Number of scale levels per octave
    pub num_scales: usize,
    /// Hessian response threshold for keypoint detection
    pub hessian_threshold: f32,
    /// Use extended 128-dim descriptor (vs 64-dim)
    pub extended: bool,
    /// Skip orientation assignment (upright SURF)
    pub upright: bool,
    /// Initial sampling step in pixels
    pub initial_step: usize,
}

impl Default for SurfConfig {
    fn default() -> Self {
        Self {
            num_octaves: 4,
            num_scales: 4,
            hessian_threshold: 100.0,
            extended: false,
            upright: false,
            initial_step: 2,
        }
    }
}

/// SURF detector
pub struct SurfDetector {
    config: SurfConfig,
}

impl Default for SurfDetector {
    fn default() -> Self {
        Self::new(SurfConfig::default())
    }
}

impl SurfDetector {
    /// Create a new SURF detector with given configuration
    pub fn new(config: SurfConfig) -> Self {
        Self { config }
    }

    /// Detect SURF keypoints in an image
    ///
    /// # Arguments
    ///
    /// * `img` - Input image
    ///
    /// # Returns
    ///
    /// * Result containing vector of detected keypoints
    pub fn detect(&self, img: &DynamicImage) -> Result<Vec<SurfKeyPoint>> {
        let gray = img.to_luma8();
        let (width, height) = gray.dimensions();

        // Compute integral image
        let integral = self.compute_integral_image(&gray)?;

        // Build scale space and detect keypoints
        let keypoints = self.detect_keypoints(&integral, width as usize, height as usize)?;

        Ok(keypoints)
    }

    /// Compute SURF descriptors for detected keypoints
    ///
    /// # Arguments
    ///
    /// * `img` - Input image
    /// * `keypoints` - Detected keypoints
    ///
    /// # Returns
    ///
    /// * Result containing vector of descriptors
    pub fn compute(
        &self,
        img: &DynamicImage,
        keypoints: &[SurfKeyPoint],
    ) -> Result<Vec<SurfDescriptor>> {
        let gray = img.to_luma8();
        let integral = self.compute_integral_image(&gray)?;

        let mut descriptors = Vec::with_capacity(keypoints.len());

        for kp in keypoints {
            if let Ok(desc_vec) = self.compute_descriptor(&integral, kp) {
                descriptors.push(SurfDescriptor {
                    keypoint: kp.clone(),
                    vector: desc_vec,
                });
            }
        }

        Ok(descriptors)
    }

    /// Detect and compute SURF features in one step
    ///
    /// # Arguments
    ///
    /// * `img` - Input image
    ///
    /// # Returns
    ///
    /// * Result containing vector of descriptors with keypoints
    pub fn detect_and_compute(&self, img: &DynamicImage) -> Result<Vec<SurfDescriptor>> {
        let keypoints = self.detect(img)?;
        self.compute(img, &keypoints)
    }

    /// Compute integral image from grayscale image
    fn compute_integral_image(&self, img: &GrayImage) -> Result<Array2<f64>> {
        let (width, height) = img.dimensions();
        let mut integral = Array2::zeros((height as usize + 1, width as usize + 1));

        // Build integral image: I(x,y) = sum of all pixels above and to the left
        for y in 0..height as usize {
            let mut row_sum = 0.0;
            for x in 0..width as usize {
                let pixel_val = img.get_pixel(x as u32, y as u32)[0] as f64;
                row_sum += pixel_val;
                integral[[y + 1, x + 1]] = row_sum + integral[[y, x + 1]];
            }
        }

        Ok(integral)
    }

    /// Sum of the pixels in the box of `w` by `h` pixels that starts at (x, y)
    ///
    /// Parts of the box beyond the edge of the image count as zero.
    fn box_filter(&self, integral: &Array2<f64>, x: i32, y: i32, w: i32, h: i32) -> f64 {
        let (height, width) = integral.dim();

        // Clamp coordinates to valid range
        let x1 = (x).max(0).min(width as i32 - 1) as usize;
        let y1 = (y).max(0).min(height as i32 - 1) as usize;
        let x2 = (x + w).max(0).min(width as i32 - 1) as usize;
        let y2 = (y + h).max(0).min(height as i32 - 1) as usize;

        // Use integral image for fast box filter
        integral[[y2, x2]] + integral[[y1, x1]] - integral[[y1, x2]] - integral[[y2, x1]]
    }

    /// Determinant of the Hessian approximated by box filters of side 3 · `lobe`
    ///
    /// The weights of every filter sum to zero and the result is divided by the area of the
    /// filter, so that even areas give zero and the scales can be compared (Bay, Ess,
    /// Tuytelaars, Van Gool: Speeded-Up Robust Features, 2008, section 3.2).
    fn hessian_response(&self, integral: &Array2<f64>, x: usize, y: usize, lobe: usize) -> f64 {
        let l = lobe as i32;
        let x = x as i32;
        let y = y as i32;
        let side = 3 * l;
        let area = f64::from(side * side);

        let dxx = self.box_filter(integral, x - side / 2, y - (l - 1), side, 2 * l - 1)
            - 3.0 * self.box_filter(integral, x - l / 2, y - (l - 1), l, 2 * l - 1);
        let dyy = self.box_filter(integral, x - (l - 1), y - side / 2, 2 * l - 1, side)
            - 3.0 * self.box_filter(integral, x - (l - 1), y - l / 2, 2 * l - 1, l);
        let dxy = self.box_filter(integral, x + 1, y + 1, l, l)
            + self.box_filter(integral, x - l, y - l, l, l)
            - self.box_filter(integral, x - l, y + 1, l, l)
            - self.box_filter(integral, x + 1, y - l, l, l);

        (dxx * dyy - 0.81 * dxy * dxy) / (area * area)
    }

    /// Detect keypoints across scale space
    fn detect_keypoints(
        &self,
        integral: &Array2<f64>,
        width: usize,
        height: usize,
    ) -> Result<Vec<SurfKeyPoint>> {
        let mut keypoints = Vec::new();

        for octave in 0..self.config.num_octaves {
            // Filter sides 9, 15, 21, 27 for an initial step of 1, and wider by the octave
            let levels: Vec<(usize, usize, Array2<f64>)> = (0..self.config.num_scales)
                .map(|index| self.config.initial_step * (1 << octave) * (index + 1))
                .map(|scale| (scale, 2 * scale + 1))
                .take_while(|(_, lobe)| 3 * lobe <= width.min(height))
                .map(|(scale, lobe)| {
                    let margin = 3 * lobe / 2;
                    let mut responses = Array2::zeros((height, width));
                    for y in margin..height - margin {
                        for x in margin..width - margin {
                            responses[[y, x]] = self.hessian_response(integral, x, y, lobe);
                        }
                    }
                    (scale, margin, responses)
                })
                .collect();

            // Only levels of one octave follow each other in scale
            for (index, window) in levels.windows(3).enumerate() {
                let (_, _, prev) = &window[0];
                let (scale, _, current) = &window[1];
                let (_, margin, next) = &window[2];
                let margin = margin + 1;

                for y in margin..height.saturating_sub(margin) {
                    for x in margin..width.saturating_sub(margin) {
                        let response = current[[y, x]];
                        if response <= 0.0
                            || response < f64::from(self.config.hessian_threshold)
                            || !self.is_local_maximum(response, current, prev, next, x, y)
                        {
                            continue;
                        }
                        let orientation = if self.config.upright {
                            0.0
                        } else {
                            self.compute_orientation(integral, x, y, *scale)
                        };
                        keypoints.push(SurfKeyPoint {
                            x: x as f32,
                            y: y as f32,
                            scale: *scale as f32,
                            orientation,
                            response: response as f32,
                            octave,
                            scale_index: index + 1,
                        });
                    }
                }
            }
        }

        Ok(keypoints)
    }

    /// Check if a point is a local maximum in 3x3x3 neighborhood
    fn is_local_maximum(
        &self,
        value: f64,
        current: &Array2<f64>,
        prev: &Array2<f64>,
        next: &Array2<f64>,
        x: usize,
        y: usize,
    ) -> bool {
        for ny in y - 1..=y + 1 {
            for nx in x - 1..=x + 1 {
                // Of equal neighbours, as box filters give them on artificial images, the
                // first one counts
                let here = current[[ny, nx]];
                if here > value
                    || (here == value && (ny, nx) < (y, x))
                    || prev[[ny, nx]] >= value
                    || next[[ny, nx]] > value
                {
                    return false;
                }
            }
        }
        true
    }

    /// Compute dominant orientation for a keypoint
    ///
    /// The wavelet responses within 6 scales of the keypoint are summed over a window of 60
    /// degrees that turns around the keypoint; the longest sum gives the direction.
    fn compute_orientation(&self, integral: &Array2<f64>, x: usize, y: usize, scale: usize) -> f32 {
        let step = scale as i32;
        let mut responses = Vec::new();
        for v in -6..=6i32 {
            for u in -6..=6i32 {
                let distance_sq = u * u + v * v;
                if distance_sq > 36 {
                    continue;
                }
                let (px, py) = (x as i32 + u * step, y as i32 + v * step);
                if let Some((dx, dy)) = self.haar(integral, px, py, scale) {
                    // Gaussian with a standard deviation of 2 scales
                    let weight = (-f64::from(distance_sq) / 8.0).exp();
                    responses.push((dy.atan2(dx), weight * dx, weight * dy));
                }
            }
        }

        const WINDOW: f64 = std::f64::consts::FRAC_PI_3;
        let mut longest = (0.0f64, 0.0f64, 0.0f64);
        for &(start, _, _) in &responses {
            let (sum_x, sum_y) = responses
                .iter()
                .filter(|(angle, _, _)| {
                    (angle - start).rem_euclid(2.0 * std::f64::consts::PI) < WINDOW
                })
                .fold((0.0, 0.0), |(sx, sy), &(_, dx, dy)| (sx + dx, sy + dy));
            let length = sum_x.hypot(sum_y);
            if length > longest.0 {
                longest = (length, sum_x, sum_y);
            }
        }
        longest.2.atan2(longest.1) as f32
    }

    /// Haar wavelet responses in x and y direction, centred on a pixel
    ///
    /// `None` where the wavelet leaves the image: its missing part would look like an edge.
    fn haar(&self, integral: &Array2<f64>, x: i32, y: i32, scale: usize) -> Option<(f64, f64)> {
        let s = scale as i32;
        let (rows, cols) = integral.dim();
        if x < s || y < s || x + s + 1 >= cols as i32 || y + s + 1 >= rows as i32 {
            return None;
        }
        let side = 2 * s + 1;
        let dx = self.box_filter(integral, x + 1, y - s, s, side)
            - self.box_filter(integral, x - s, y - s, s, side);
        let dy = self.box_filter(integral, x - s, y + 1, side, s)
            - self.box_filter(integral, x - s, y - s, side, s);
        Some((dx, dy))
    }

    /// Compute SURF descriptor for a keypoint
    ///
    /// The square of 20 scales around the keypoint is turned to its orientation and has 4x4
    /// cells of 5x5 samples each.
    fn compute_descriptor(&self, integral: &Array2<f64>, kp: &SurfKeyPoint) -> Result<Vec<f32>> {
        const CELLS: usize = 4;
        const SAMPLES: usize = 5;

        let scale = (kp.scale.round() as usize).max(1);
        let per_cell = if self.config.extended { 8 } else { 4 };
        let mut descriptor = vec![0.0f64; CELLS * CELLS * per_cell];
        let (sin_theta, cos_theta) = f64::from(kp.orientation).sin_cos();

        // Distance of a sample from the keypoint along an axis of the turned square, in scales
        let offset = |k: usize| k as f64 - (CELLS * SAMPLES - 1) as f64 / 2.0;

        for i in 0..CELLS * SAMPLES {
            for j in 0..CELLS * SAMPLES {
                let (u, v) = (offset(i), offset(j));
                let s = scale as f64;
                let px = f64::from(kp.x) + s * (cos_theta * u - sin_theta * v);
                let py = f64::from(kp.y) + s * (sin_theta * u + cos_theta * v);
                let Some((gx, gy)) =
                    self.haar(integral, px.round() as i32, py.round() as i32, scale)
                else {
                    continue;
                };

                // Gaussian with a standard deviation of 3.3 scales
                let weight = (-(u * u + v * v) / (2.0 * 3.3 * 3.3)).exp();
                let dx = weight * (cos_theta * gx + sin_theta * gy);
                let dy = weight * (cos_theta * gy - sin_theta * gx);

                let start = (i / SAMPLES * CELLS + j / SAMPLES) * per_cell;
                let cell = &mut descriptor[start..start + per_cell];
                if self.config.extended {
                    // The sums over dx are split by the sign of dy and the other way round
                    let by_dy = if dy < 0.0 { 0 } else { 2 };
                    let by_dx = if dx < 0.0 { 4 } else { 6 };
                    cell[by_dy] += dx;
                    cell[by_dy + 1] += dx.abs();
                    cell[by_dx] += dy;
                    cell[by_dx + 1] += dy.abs();
                } else {
                    cell[0] += dx;
                    cell[1] += dy;
                    cell[2] += dx.abs();
                    cell[3] += dy.abs();
                }
            }
        }

        let norm = descriptor.iter().map(|v| v * v).sum::<f64>().sqrt();
        let factor = if norm > 0.0 { 1.0 / norm } else { 0.0 };
        Ok(descriptor.iter().map(|v| (v * factor) as f32).collect())
    }
}

/// Convenience function to detect SURF keypoints
///
/// # Arguments
///
/// * `img` - Input image
/// * `config` - SURF configuration
///
/// # Returns
///
/// * Result containing vector of keypoints
///
/// # Example
///
/// ```rust,no_run
/// use scirs2_vision::feature::surf::{detect_surf, SurfConfig};
/// use image::open;
///
/// fn main() {
///     let img = open("image.jpg").expect("image.jpg");
///     let keypoints = detect_surf(&img, &SurfConfig::default()).expect("surf");
///     println!("Detected {} SURF keypoints", keypoints.len());
/// }
/// ```
pub fn detect_surf(img: &DynamicImage, config: &SurfConfig) -> Result<Vec<SurfKeyPoint>> {
    let detector = SurfDetector::new(config.clone());
    detector.detect(img)
}

/// Convenience function to compute SURF descriptors
///
/// # Arguments
///
/// * `img` - Input image
/// * `keypoints` - Detected keypoints
/// * `config` - SURF configuration
///
/// # Returns
///
/// * Result containing vector of descriptors
pub fn compute_surf_descriptors(
    img: &DynamicImage,
    keypoints: &[SurfKeyPoint],
    config: &SurfConfig,
) -> Result<Vec<SurfDescriptor>> {
    let detector = SurfDetector::new(config.clone());
    detector.compute(img, keypoints)
}

/// Convenience function to detect and compute SURF features
///
/// # Arguments
///
/// * `img` - Input image
/// * `config` - SURF configuration
///
/// # Returns
///
/// * Result containing vector of descriptors with keypoints
pub fn detect_and_compute_surf(
    img: &DynamicImage,
    config: &SurfConfig,
) -> Result<Vec<SurfDescriptor>> {
    let detector = SurfDetector::new(config.clone());
    detector.detect_and_compute(img)
}

#[cfg(test)]
mod tests {
    use super::*;
    use image::RgbImage;

    #[test]
    fn test_surf_detector_creation() {
        let config = SurfConfig::default();
        let detector = SurfDetector::new(config);
        assert_eq!(detector.config.num_octaves, 4);
    }

    #[test]
    fn test_integral_image() {
        let img = GrayImage::new(10, 10);
        let detector = SurfDetector::default();
        let integral = detector.compute_integral_image(&img);
        assert!(integral.is_ok());
        let integral = integral.expect("integral image computation should succeed");
        assert_eq!(integral.dim(), (11, 11));
    }

    #[test]
    fn test_surf_detection() {
        let img = DynamicImage::ImageRgb8(RgbImage::new(100, 100));
        let config = SurfConfig {
            hessian_threshold: 500.0, // Higher threshold for simple test image
            ..Default::default()
        };

        let keypoints = detect_surf(&img, &config);
        assert!(keypoints.is_ok());
    }

    #[test]
    fn test_surf_detect_and_compute() {
        let img = DynamicImage::ImageRgb8(RgbImage::new(100, 100));
        let config = SurfConfig {
            hessian_threshold: 500.0,
            ..Default::default()
        };

        let descriptors = detect_and_compute_surf(&img, &config);
        assert!(descriptors.is_ok());
    }

    #[test]
    fn test_surf_extended_descriptor() {
        let img = DynamicImage::ImageRgb8(RgbImage::new(100, 100));
        let config = SurfConfig {
            extended: true,
            hessian_threshold: 500.0,
            ..Default::default()
        };

        let descriptors = detect_and_compute_surf(&img, &config);
        assert!(descriptors.is_ok());

        if let Ok(descs) = descriptors {
            for desc in descs {
                assert_eq!(desc.vector.len(), 128);
            }
        }
    }

    #[test]
    fn test_surf_upright() {
        let img = DynamicImage::ImageRgb8(RgbImage::new(100, 100));
        let config = SurfConfig {
            upright: true,
            hessian_threshold: 500.0,
            ..Default::default()
        };

        let keypoints = detect_surf(&img, &config);
        assert!(keypoints.is_ok());

        if let Ok(kps) = keypoints {
            for kp in kps {
                assert_eq!(kp.orientation, 0.0);
            }
        }
    }

    /// Bright square of side `side` on a dark ground
    fn square(size: u32, left: u32, top: u32, side: u32) -> DynamicImage {
        DynamicImage::ImageLuma8(GrayImage::from_fn(size, size, |x, y| {
            let inside = (left..left + side).contains(&x) && (top..top + side).contains(&y);
            image::Luma([if inside { 200 } else { 30 }])
        }))
    }

    #[test]
    fn even_image_has_no_keypoints() {
        let img = DynamicImage::ImageLuma8(GrayImage::from_pixel(80, 80, image::Luma([180])));
        let config = SurfConfig {
            hessian_threshold: 0.0,
            ..Default::default()
        };
        assert!(detect_surf(&img, &config).expect("detect_surf").is_empty());
    }

    #[test]
    fn square_is_found_at_its_centre() {
        let config = SurfConfig {
            initial_step: 1,
            ..Default::default()
        };
        let keypoints = detect_surf(&square(80, 30, 40, 7), &config).expect("detect_surf");
        let best = keypoints
            .iter()
            .max_by(|a, b| a.response.total_cmp(&b.response))
            .expect("keypoint");
        assert!((best.x - 33.0).abs() <= 1.0 && (best.y - 43.0).abs() <= 1.0);
    }

    /// Wavelets around these keypoints reach beyond every edge of the image
    #[test]
    fn keypoints_near_the_edge() {
        for initial_step in [1, 2] {
            for (left, top) in [(10, 10), (43, 10), (10, 43), (43, 43), (26, 10)] {
                for extended in [false, true] {
                    let config = SurfConfig {
                        initial_step,
                        extended,
                        hessian_threshold: 1.0,
                        ..Default::default()
                    };
                    let step = initial_step as u32;
                    let img = square(60 * step, left * step, top * step, 7 * step);
                    let found = detect_and_compute_surf(&img, &config).expect("surf");
                    assert!(!found.is_empty(), "step {initial_step} at {left}, {top}");
                    for surf in found {
                        let norm: f32 = surf.vector.iter().map(|v| v * v).sum();
                        assert!((norm - 1.0).abs() < 1e-4);
                    }
                }
            }
        }
        // Keypoints given by the caller may lie on the edge itself
        let detector = SurfDetector::default();
        for (x, y) in [(0.0, 0.0), (59.0, 0.0), (0.0, 59.0), (59.0, 59.0)] {
            let keypoint = SurfKeyPoint {
                x,
                y,
                scale: 2.0,
                orientation: 0.7,
                response: 1.0,
                octave: 0,
                scale_index: 1,
            };
            let found = detector
                .compute(&square(60, 20, 20, 9), &[keypoint])
                .expect("compute");
            assert!(found[0].vector.iter().all(|v| v.is_finite()));
        }
    }

    /// The image turned by 90 degrees has the same keypoints with the same descriptors
    #[test]
    fn descriptors_follow_the_rotation_of_the_image() {
        let size = 90u32;
        let value = |x: u32, y: u32| {
            let (x, y) = (f64::from(x), f64::from(y));
            let blob = |cx: f64, cy: f64, r: f64, h: f64| {
                h * (-((x - cx).powi(2) + (y - cy).powi(2)) / (2.0 * r * r)).exp()
            };
            (40.0
                + blob(40.0, 44.0, 4.0, 120.0)
                + blob(55.0, 40.0, 6.0, 60.0)
                + blob(44.0, 62.0, 5.0, 45.0)) as u8
        };
        let img = GrayImage::from_fn(size, size, |x, y| image::Luma([value(x, y)]));
        let turned = GrayImage::from_fn(size, size, |x, y| *img.get_pixel(y, size - 1 - x));
        for extended in [false, true] {
            let config = SurfConfig {
                extended,
                initial_step: 1,
                ..Default::default()
            };
            let compute = |img: &GrayImage| {
                detect_and_compute_surf(&DynamicImage::ImageLuma8(img.clone()), &config)
                    .expect("surf")
            };
            let (first, second) = (compute(&img), compute(&turned));
            assert!(!first.is_empty());
            assert_eq!(first.len(), second.len());
            for a in &first {
                let position = (size as f32 - 1.0 - a.keypoint.y, a.keypoint.x);
                let b = second
                    .iter()
                    .find(|b| {
                        (b.keypoint.x, b.keypoint.y) == position
                            && b.keypoint.scale == a.keypoint.scale
                    })
                    .expect("turned keypoint");
                let turn = b.keypoint.orientation - a.keypoint.orientation;
                assert!((turn.cos()).abs() < 1e-4 && turn.sin() > 0.0, "turn {turn}");
                let distance: f32 = a
                    .vector
                    .iter()
                    .zip(&b.vector)
                    .map(|(p, q)| (p - q).powi(2))
                    .sum();
                assert!(distance.sqrt() < 0.05, "distance {}", distance.sqrt());
            }
        }
    }
}
