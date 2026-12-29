// ToPrimitive is not used, removing import

use crate::error::{Result, VisionError};
use crate::feature::image_to_array;
use image::{DynamicImage, GrayImage, ImageBuffer, Luma};
use scirs2_core::ndarray::Array2;

pub mod bilateral;
pub mod gamma;
pub mod guided_filter;
pub mod morphology;
pub mod nlm_denoise;
pub mod retinex;

pub use bilateral::{
    bilateral_filter_advanced, fast_bilateral_filter, joint_bilateral_filter, BilateralParams,
};
pub use gamma::{adaptive_gamma_correction, auto_gamma_correction, gamma_correction};
pub use guided_filter::{fast_guided_filter, guided_filter, guided_filter_color};
pub use morphology::{
    black_hat, closing, dilate, erode, morphological_gradient, opening, top_hat, StructuringElement,
};
pub use nlm_denoise::{nlm_denoise, nlm_denoise_color, nlm_denoise_parallel};
pub use retinex::{
    adaptive_retinex, msrcr, multi_scale_retinex, retinex_with_clahe, single_scale_retinex,
};

/// Convert an image to grayscale
///
/// # Arguments
///
/// * `img` - Input image
///
/// # Returns
///
/// * Grayscale image
#[allow(dead_code)]
pub fn to_grayscale(img: &DynamicImage) -> GrayImage {
    img.to_luma8()
}

/// Normalize image brightness and contrast
///
/// # Arguments
///
/// * `img` - Input image
/// * `min_out` - Minimum output intensity (0.0 to 1.0)
/// * `max_out` - Maximum output intensity (0.0 to 1.0)
///
/// # Returns
///
/// * Result containing the normalized image
#[allow(dead_code)]
pub fn normalize_brightness(
    img: &DynamicImage,
    min_out: f32,
    max_out: f32,
) -> Result<DynamicImage> {
    if !(0.0..=1.0).contains(&min_out) || !(0.0..=1.0).contains(&max_out) || min_out >= max_out {
        return Err(VisionError::InvalidParameter(
            "Output intensity range must be within [0, 1] and min_out < max_out".to_string(),
        ));
    }

    // Convert to grayscale and then to array
    let gray = img.to_luma8();
    let (width, height) = gray.dimensions();

    // Find min and max values
    let mut min_val = 255;
    let mut max_val = 0;

    for pixel in gray.pixels() {
        let val = pixel[0];
        if val < min_val {
            min_val = val;
        }
        if val > max_val {
            max_val = val;
        }
    }

    // Handle edge case: if all pixels have the same value
    if min_val == max_val {
        return Ok(img.clone());
    }

    // Create output image
    let mut result = ImageBuffer::new(width, height);

    // Map input range to output range
    let scale = (max_out - min_out) / (max_val as f32 - min_val as f32);
    let offset = min_out - min_val as f32 * scale;

    for y in 0..height {
        for x in 0..width {
            let val = gray.get_pixel(x, y)[0];
            let new_val = (val as f32 * scale + offset) * 255.0;
            result.put_pixel(x, y, Luma([new_val.clamp(0.0, 255.0) as u8]));
        }
    }

    Ok(DynamicImage::ImageLuma8(result))
}

/// Apply histogram equalization to enhance contrast
///
/// # Arguments
///
/// * `img` - Input image
///
/// # Returns
///
/// * Result containing the contrast-enhanced image
#[allow(dead_code)]
pub fn equalize_histogram(img: &DynamicImage) -> Result<DynamicImage> {
    // Convert to grayscale
    let gray = img.to_luma8();
    let (width, height) = gray.dimensions();
    let total_pixels = width * height;

    // Calculate histogram
    let mut histogram = [0u32; 256];
    for pixel in gray.pixels() {
        histogram[pixel[0] as usize] += 1;
    }

    // Calculate cumulative distribution function
    let mut cdf = [0u32; 256];
    cdf[0] = histogram[0];
    for i in 1..256 {
        cdf[i] = cdf[i - 1] + histogram[i];
    }

    // Find first non-zero value in CDF
    let cdf_min = cdf.iter().find(|&&x| x > 0).unwrap_or(&0);

    // Create mapping function
    let mut mapping = [0u8; 256];
    for i in 0..256 {
        mapping[i] =
            (((cdf[i] - cdf_min) as f32 / (total_pixels - cdf_min) as f32) * 255.0).round() as u8;
    }

    // Apply mapping to create equalized image
    let mut result = ImageBuffer::new(width, height);
    for (x, y, pixel) in gray.enumerate_pixels() {
        result.put_pixel(x, y, Luma([mapping[pixel[0] as usize]]));
    }

    Ok(DynamicImage::ImageLuma8(result))
}

/// Apply Gaussian blur to reduce noise
///
/// # Arguments
///
/// * `img` - Input image
/// * `sigma` - Standard deviation of the Gaussian kernel
///
/// # Returns
///
/// * Result containing the blurred image
#[allow(dead_code)]
pub fn gaussian_blur(img: &DynamicImage, sigma: f32) -> Result<DynamicImage> {
    let result = blurred_intensities(img, sigma)?;
    let (height, width) = result.dim();

    // Convert back to image
    let mut blurred = ImageBuffer::new(width as u32, height as u32);

    for y in 0..height {
        for x in 0..width {
            let value = (result[[y, x]] * 255.0).clamp(0.0, 255.0) as u8;
            blurred.put_pixel(x as u32, y as u32, Luma([value]));
        }
    }

    Ok(DynamicImage::ImageLuma8(blurred))
}

/// The blurred image before it is rounded to 8 bits, with intensities from 0 to 1
fn blurred_intensities(img: &DynamicImage, sigma: f32) -> Result<Array2<f32>> {
    if sigma <= 0.0 {
        return Err(VisionError::InvalidParameter(
            "Sigma must be positive".to_string(),
        ));
    }

    // Convert to array
    let array = image_to_array(img)?;
    let (height, width) = array.dim();

    // Determine kernel size based on sigma (3-sigma rule)
    let kernel_radius = (3.0 * sigma).ceil() as usize;
    let kernelsize = 2 * kernel_radius + 1;

    // Create Gaussian kernel
    let mut kernel = Array2::zeros((kernelsize, kernelsize));
    let two_sigma_sq = 2.0 * sigma * sigma;
    let mut sum = 0.0;

    for y in 0..kernelsize {
        for x in 0..kernelsize {
            let dy = (y as isize - kernel_radius as isize) as f32;
            let dx = (x as isize - kernel_radius as isize) as f32;
            let exponent = -(dx * dx + dy * dy) / two_sigma_sq;
            let value = exponent.exp();
            kernel[[y, x]] = value;
            sum += value;
        }
    }

    // Normalize kernel
    kernel.mapv_inplace(|x| x / sum);

    // Apply convolution
    let mut result = Array2::zeros((height, width));

    for y in 0..height {
        for x in 0..width {
            let mut sum = 0.0;
            let mut weight_sum = 0.0;

            for ky in 0..kernelsize {
                let iy = y as isize + (ky as isize - kernel_radius as isize);
                if iy < 0 || iy >= height as isize {
                    continue;
                }

                for kx in 0..kernelsize {
                    let ix = x as isize + (kx as isize - kernel_radius as isize);
                    if ix < 0 || ix >= width as isize {
                        continue;
                    }

                    let weight = kernel[[ky, kx]];
                    sum += array[[iy as usize, ix as usize]] * weight;
                    weight_sum += weight;
                }
            }

            // Normalize by weight sum to handle border properly
            result[[y, x]] = sum / weight_sum;
        }
    }

    Ok(result)
}

/// Apply unsharp masking to enhance edges
///
/// Each pixel becomes `original + amount * (original - blurred)`, rounded and limited to 0..=255.
///
/// # Arguments
///
/// * `img` - Input image
/// * `sigma` - Standard deviation of the Gaussian blur
/// * `amount` - Strength of sharpening (typically 0.5 to 5.0)
///
/// # Returns
///
/// * Result containing the sharpened image
///
/// # Errors
///
/// Returns an error if `amount` is negative
#[allow(dead_code)]
pub fn unsharp_mask(img: &DynamicImage, sigma: f32, amount: f32) -> Result<DynamicImage> {
    if amount < 0.0 {
        return Err(VisionError::InvalidParameter(
            "Amount must be non-negative".to_string(),
        ));
    }

    // The blur is not rounded to 8 bits: `amount` would multiply the rounding error
    let blurred = blurred_intensities(img, sigma)?;

    // Get original as grayscale
    let original = img.to_luma8();
    let (width, height) = original.dimensions();

    let mut sharpened = ImageBuffer::new(width, height);
    for y in 0..height {
        for x in 0..width {
            let value = original.get_pixel(x, y)[0] as f32;
            let blurred_value = blurred[[y as usize, x as usize]] * 255.0;
            let sharp = value + amount * (value - blurred_value);
            sharpened.put_pixel(x, y, Luma([sharp.round().clamp(0.0, 255.0) as u8]));
        }
    }

    Ok(DynamicImage::ImageLuma8(sharpened))
}

/// Apply bilateral filtering for edge-preserving noise reduction
///
/// Bilateral filtering is an edge-preserving noise reduction filter that combines
/// spatial filtering with range filtering. It smooths images while preserving edges
/// by considering both the spatial distance and the intensity difference between pixels.
///
/// This function supports both grayscale and color images. For color images, the filter is applied
/// to each color channel independently, preserving color boundaries in the image.
///
/// # Arguments
///
/// * `img` - Input image (either grayscale or color)
/// * `diameter` - The diameter of each pixel neighborhood (must be positive odd integer)
/// * `sigma_space` - Standard deviation for the spatial Gaussian kernel
/// * `sigma_color` - Standard deviation for the range/color Gaussian kernel
///
/// # Returns
///
/// * Result containing the filtered image
///
/// # Example
///
/// ```
/// use scirs2_vision::preprocessing::bilateral_filter;
/// use image::open;
///
/// let img = open("examples/input/input.jpg").unwrap();
/// let filtered = bilateral_filter(&img, 9, 75.0, 75.0).unwrap();
/// ```
///
/// # References
///
/// * Tomasi, C., & Manduchi, R. (1998). Bilateral filtering for gray and color images.
///   In Sixth International Conference on Computer Vision (IEEE Cat. No. 98CH36271) (pp. 839-846). IEEE.
#[allow(dead_code)]
pub fn bilateral_filter(
    img: &DynamicImage,
    diameter: u32,
    sigma_space: f32,
    sigma_color: f32,
) -> Result<DynamicImage> {
    // Parameter validation
    if diameter.is_multiple_of(2) || diameter == 0 {
        return Err(VisionError::InvalidParameter(
            "Diameter must be a positive odd number".to_string(),
        ));
    }

    if sigma_space <= 0.0 || sigma_color <= 0.0 {
        return Err(VisionError::InvalidParameter(
            "Sigma values must be positive".to_string(),
        ));
    }

    // Check if the image is grayscale or color by looking at the color type
    let color_type = img.color();
    let is_color = match color_type {
        image::ColorType::L8 | image::ColorType::L16 => false,
        _ => true, // Consider any non-grayscale format as color
    };

    // Process according to image type
    if is_color {
        bilateral_filter_color(img, diameter, sigma_space, sigma_color)
    } else {
        bilateral_filter_gray(img, diameter, sigma_space, sigma_color)
    }
}

/// Apply bilateral filtering to a grayscale image
#[allow(dead_code)]
fn bilateral_filter_gray(
    img: &DynamicImage,
    diameter: u32,
    sigma_space: f32,
    sigma_color: f32,
) -> Result<DynamicImage> {
    // Convert to grayscale
    let gray = img.to_luma8();
    let (width, height) = gray.dimensions();

    // Calculate the radius (half the diameter)
    let radius = (diameter / 2) as isize;

    // Precompute spatial Gaussian filter terms
    let two_sigma_space_sq = 2.0 * sigma_space * sigma_space;
    let space_kernel_size = diameter as usize;
    let mut space_kernel = Array2::zeros((space_kernel_size, space_kernel_size));

    for y in 0..space_kernel_size {
        for x in 0..space_kernel_size {
            let dx = (x as isize - radius) as f32;
            let dy = (y as isize - radius) as f32;
            let dist_sq = dx * dx + dy * dy;
            space_kernel[[y, x]] = (-dist_sq / two_sigma_space_sq).exp();
        }
    }

    // Precompute range/_color Gaussian coefficients
    let two_sigma_color_sq = 2.0 * sigma_color * sigma_color;

    // Create output image
    let mut result = ImageBuffer::new(width, height);

    // Apply bilateral filter
    for y in 0..height {
        for x in 0..width {
            let center_val = gray.get_pixel(x, y)[0] as f32;
            let mut filtered_val = 0.0;
            let mut weight_sum = 0.0;

            // Iterate through the neighborhood
            for ky in 0..space_kernel_size {
                let iy = y as isize + (ky as isize - radius);
                if iy < 0 || iy >= height as isize {
                    continue;
                }

                for kx in 0..space_kernel_size {
                    let ix = x as isize + (kx as isize - radius);
                    if ix < 0 || ix >= width as isize {
                        continue;
                    }

                    // Get neighbor pixel value
                    let neighbor_val = gray.get_pixel(ix as u32, iy as u32)[0] as f32;

                    // Calculate spatial weight
                    let spatial_weight = space_kernel[[ky, kx]];

                    // Calculate range/_color weight
                    let color_diff = center_val - neighbor_val;
                    let color_weight = (-color_diff * color_diff / two_sigma_color_sq).exp();

                    // Combine weights
                    let weight = spatial_weight * color_weight;

                    // Accumulate weighted value
                    filtered_val += neighbor_val * weight;
                    weight_sum += weight;
                }
            }

            // Normalize by total weight
            if weight_sum > 0.0 {
                filtered_val /= weight_sum;
            }

            // Set the result pixel
            let final_val = filtered_val.clamp(0.0, 255.0) as u8;
            result.put_pixel(x, y, Luma([final_val]));
        }
    }

    Ok(DynamicImage::ImageLuma8(result))
}

/// Apply bilateral filtering to a color image (RGB)
#[allow(dead_code)]
fn bilateral_filter_color(
    img: &DynamicImage,
    diameter: u32,
    sigma_space: f32,
    sigma_color: f32,
) -> Result<DynamicImage> {
    // Convert to RGB
    let rgb = img.to_rgb8();
    let (width, height) = rgb.dimensions();

    // Calculate the radius (half the diameter)
    let radius = (diameter / 2) as isize;

    // Precompute spatial Gaussian filter terms
    let two_sigma_space_sq = 2.0 * sigma_space * sigma_space;
    let space_kernel_size = diameter as usize;
    let mut space_kernel = Array2::zeros((space_kernel_size, space_kernel_size));

    for y in 0..space_kernel_size {
        for x in 0..space_kernel_size {
            let dx = (x as isize - radius) as f32;
            let dy = (y as isize - radius) as f32;
            let dist_sq = dx * dx + dy * dy;
            space_kernel[[y, x]] = (-dist_sq / two_sigma_space_sq).exp();
        }
    }

    // Precompute range/_color Gaussian coefficients
    let two_sigma_color_sq = 2.0 * sigma_color * sigma_color;

    // Create output image
    let mut result = ImageBuffer::new(width, height);

    // Apply bilateral filter to each channel
    for y in 0..height {
        for x in 0..width {
            let center_pix = rgb.get_pixel(x, y);

            // Process each _color channel separately
            let mut filtered_r = 0.0;
            let mut filtered_g = 0.0;
            let mut filtered_b = 0.0;
            let mut weight_sum_r = 0.0;
            let mut weight_sum_g = 0.0;
            let mut weight_sum_b = 0.0;

            // Iterate through the neighborhood
            for ky in 0..space_kernel_size {
                let iy = y as isize + (ky as isize - radius);
                if iy < 0 || iy >= height as isize {
                    continue;
                }

                for kx in 0..space_kernel_size {
                    let ix = x as isize + (kx as isize - radius);
                    if ix < 0 || ix >= width as isize {
                        continue;
                    }

                    // Get neighbor pixel values
                    let neighbor_pix = rgb.get_pixel(ix as u32, iy as u32);

                    // Calculate spatial weight (same for all channels)
                    let spatial_weight = space_kernel[[ky, kx]];

                    // Process red channel
                    let r_diff = center_pix[0] as f32 - neighbor_pix[0] as f32;
                    let r_weight = (-r_diff * r_diff / two_sigma_color_sq).exp();
                    let r_total_weight = spatial_weight * r_weight;
                    filtered_r += neighbor_pix[0] as f32 * r_total_weight;
                    weight_sum_r += r_total_weight;

                    // Process green channel
                    let g_diff = center_pix[1] as f32 - neighbor_pix[1] as f32;
                    let g_weight = (-g_diff * g_diff / two_sigma_color_sq).exp();
                    let g_total_weight = spatial_weight * g_weight;
                    filtered_g += neighbor_pix[1] as f32 * g_total_weight;
                    weight_sum_g += g_total_weight;

                    // Process blue channel
                    let b_diff = center_pix[2] as f32 - neighbor_pix[2] as f32;
                    let b_weight = (-b_diff * b_diff / two_sigma_color_sq).exp();
                    let b_total_weight = spatial_weight * b_weight;
                    filtered_b += neighbor_pix[2] as f32 * b_total_weight;
                    weight_sum_b += b_total_weight;
                }
            }

            // Normalize by total weights
            let final_r = if weight_sum_r > 0.0 {
                (filtered_r / weight_sum_r).clamp(0.0, 255.0) as u8
            } else {
                center_pix[0]
            };

            let final_g = if weight_sum_g > 0.0 {
                (filtered_g / weight_sum_g).clamp(0.0, 255.0) as u8
            } else {
                center_pix[1]
            };

            let final_b = if weight_sum_b > 0.0 {
                (filtered_b / weight_sum_b).clamp(0.0, 255.0) as u8
            } else {
                center_pix[2]
            };

            // Set the result pixel
            result.put_pixel(x, y, image::Rgb([final_r, final_g, final_b]));
        }
    }

    Ok(DynamicImage::ImageRgb8(result))
}

/// Apply median filtering to remove salt-and-pepper noise
///
/// Median filtering is especially effective at removing salt-and-pepper noise
/// while preserving edges better than linear smoothing filters like Gaussian blur.
/// It replaces each pixel with the median value of its neighborhood.
///
/// # Arguments
///
/// * `img` - Input image
/// * `kernelsize` - Size of the square kernel (must be a positive odd integer)
///
/// # Returns
///
/// * Result containing the filtered image
///
/// # Example
///
/// ```
/// use scirs2_vision::preprocessing::median_filter;
/// use image::open;
///
/// let img = open("examples/input/input.jpg").unwrap();
/// let filtered = median_filter(&img, 3).unwrap();
/// ```
#[allow(dead_code)]
pub fn median_filter(img: &DynamicImage, kernelsize: u32) -> Result<DynamicImage> {
    // Parameter validation
    if kernelsize.is_multiple_of(2) || kernelsize == 0 {
        return Err(VisionError::InvalidParameter(
            "Kernel _size must be a positive odd number".to_string(),
        ));
    }

    // Convert to grayscale
    let gray = img.to_luma8();
    let (width, height) = gray.dimensions();

    // Calculate the radius
    let radius = (kernelsize / 2) as isize;

    // Create output image
    let mut result = ImageBuffer::new(width, height);

    // Apply median filter
    for y in 0..height {
        for x in 0..width {
            // Collect pixel values in the neighborhood
            let mut neighborhood = Vec::with_capacity((kernelsize * kernelsize) as usize);

            for ky in 0..kernelsize {
                let iy = y as isize + (ky as isize - radius);
                if iy < 0 || iy >= height as isize {
                    continue;
                }

                for kx in 0..kernelsize {
                    let ix = x as isize + (kx as isize - radius);
                    if ix < 0 || ix >= width as isize {
                        continue;
                    }

                    // Get neighbor pixel value
                    let val = gray.get_pixel(ix as u32, iy as u32)[0];
                    neighborhood.push(val);
                }
            }

            // Sort the neighborhood values and find the median
            neighborhood.sort_unstable();
            let median_idx = neighborhood.len() / 2;
            let median_val = if neighborhood.is_empty() {
                // Fallback in case the neighborhood is empty (which shouldn't happen)
                gray.get_pixel(x, y)[0]
            } else {
                neighborhood[median_idx]
            };

            // Set the result pixel
            result.put_pixel(x, y, Luma([median_val]));
        }
    }

    Ok(DynamicImage::ImageLuma8(result))
}

/// Apply Contrast Limited Adaptive Histogram Equalization (CLAHE)
///
/// CLAHE is an advanced form of adaptive histogram equalization where contrast
/// enhancement is limited to avoid amplifying noise. The image is divided into
/// tiles, and histogram equalization is applied to each tile. The results are
/// then bilinearly interpolated to eliminate artifacts at tile boundaries.
///
/// # Arguments
///
/// * `img` - Input image
/// * `tile_size` - Width and height of a tile in pixels. A tile needs enough pixels for a
///   histogram: with 8 x 8 pixels the contrast can hardly be raised, an eighth of the image is usual
/// * `cliplimit` - Highest count of a histogram bin, in units of the mean count. 1.0 allows the
///   least contrast, 2.0 to 4.0 are typical, 256.0 is no limit
///
/// The method and its rounding are those of OpenCV's `createCLAHE(cliplimit, (nx, ny))` with
/// `nx = width / tile_size` and `ny = height / tile_size`. An image that is not a multiple of
/// `tile_size` is continued by its mirror image to fill the last tiles.
///
/// # Returns
///
/// * Result containing the contrast-enhanced image
///
/// # Example
///
/// ```
/// use scirs2_vision::preprocessing::clahe;
/// use image::open;
///
/// let img = open("examples/input/input.jpg").unwrap();
/// let enhanced = clahe(&img, 8, 2.0).unwrap();
/// ```
///
/// # Errors
///
/// Returns an error if `tile_size` is zero or if `cliplimit` is less than 1.0
///
/// # References
///
/// * Zuiderveld, K. (1994). Contrast limited adaptive histogram equalization.
///   In Graphics gems IV (pp. 474-485). Academic Press Professional, Inc.
#[allow(dead_code)]
pub fn clahe(img: &DynamicImage, tile_size: u32, cliplimit: f32) -> Result<DynamicImage> {
    // Parameter validation
    if tile_size == 0 {
        return Err(VisionError::InvalidParameter(
            "Tile _size must be positive".to_string(),
        ));
    }

    if cliplimit < 1.0 {
        return Err(VisionError::InvalidParameter(
            "Clip _limit must be at least 1.0".to_string(),
        ));
    }

    // Convert to grayscale
    let gray = img.to_luma8();
    let (width, height) = gray.dimensions();

    if width == 0 || height == 0 {
        return Ok(DynamicImage::ImageLuma8(gray));
    }

    const BINS: usize = 256;
    let nx_tiles = width.div_ceil(tile_size) as usize;
    let ny_tiles = height.div_ceil(tile_size) as usize;
    let tile = tile_size as usize;
    let tile_area = tile as u64 * tile as u64;

    // Position inside of an axis of n pixels when it is continued by its mirror image
    let mirror = |i: usize, n: usize| -> u32 {
        let period = (2 * n - 2).max(1);
        let i = i % period;
        i.min(period - i) as u32
    };

    let limit = ((cliplimit as f64 * tile_area as f64 / BINS as f64) as u64).max(1);
    let scale = 255.0 / tile_area as f32;

    // The mapping of the grey values for the centre of each tile
    let mut maps = Vec::with_capacity(nx_tiles * ny_tiles);
    for tile_y in 0..ny_tiles {
        for tile_x in 0..nx_tiles {
            let mut histogram = [0u64; BINS];
            for y in tile_y * tile..(tile_y + 1) * tile {
                let y = mirror(y, height as usize);
                for x in tile_x * tile..(tile_x + 1) * tile {
                    let x = mirror(x, width as usize);
                    histogram[gray.get_pixel(x, y)[0] as usize] += 1;
                }
            }

            // Cut the high bins and spread what was cut over all of them
            let mut excess = 0;
            for count in histogram.iter_mut() {
                excess += count.saturating_sub(limit);
                *count = (*count).min(limit);
            }
            let share = excess / BINS as u64;
            let rest = (excess % BINS as u64) as usize;
            for count in histogram.iter_mut() {
                *count += share;
            }
            if let Some(step) = BINS.checked_div(rest) {
                for count in histogram.iter_mut().step_by(step).take(rest) {
                    *count += 1;
                }
            }

            let mut map = [0.0f32; BINS];
            let mut sum = 0;
            for (value, count) in map.iter_mut().zip(histogram) {
                sum += count;
                *value = (sum as f32 * scale).round_ties_even().min(255.0);
            }
            maps.push(map);
        }
    }

    // The two tiles whose centres enclose a pixel, and the weight of the second one
    let neighbours = |i: u32, tiles: usize| -> (usize, usize, f32) {
        let position = i as f32 / tile_size as f32 - 0.5;
        let first = position.floor();
        let weight = position - first;
        let second = ((first + 1.0) as usize).min(tiles - 1);
        (first.max(0.0) as usize, second, weight)
    };

    let mut result = ImageBuffer::new(width, height);
    for y in 0..height {
        let (top, bottom, wy) = neighbours(y, ny_tiles);
        for x in 0..width {
            let (left, right, wx) = neighbours(x, nx_tiles);
            let value = gray.get_pixel(x, y)[0] as usize;
            let at = |row: usize, column: usize| maps[row * nx_tiles + column][value];
            let upper = at(top, left) * (1.0 - wx) + at(top, right) * wx;
            let lower = at(bottom, left) * (1.0 - wx) + at(bottom, right) * wx;
            let mapped = (upper * (1.0 - wy) + lower * wy).round_ties_even();
            result.put_pixel(x, y, Luma([mapped.clamp(0.0, 255.0) as u8]));
        }
    }

    Ok(DynamicImage::ImageLuma8(result))
}
