use scirs2_core::ndarray::s;
// Non-Local Means denoising module
//
// This module implements Non-Local Means (NLM) denoising techniques for signal and image
// processing. NLM leverages the redundancy in signals by comparing patches rather than individual
// points, allowing for better detail preservation than traditional filters.
//
// The implementation includes:
// - 1D Non-Local Means for signals
// - 2D Non-Local Means for images
// - Fast approximations for efficient computation
// - Block-matching variants for improved performance
//
// # Example
// ```
// use scirs2_core::ndarray::{Array1, Array2};
// use scirs2_signal::nlm::{nlm_denoise_1d, nlm_denoise_2d, NlmConfig};
// use scirs2_core::random::{Rng, RngExt};
//
// // Create a test signal
// let n = 500;
// let mut clean_signal = Array1::zeros(n);
// for i in 100..400 {
//     clean_signal[i] = 1.0;
// }
//
// // Add noise
// let mut rng = scirs2_core::random::rng();
// let mut noisy_signal = clean_signal.clone();
// for i in 0..n {
//     noisy_signal[i] += 0.2 * rng.random_range(-1.0..1.0);
// }
//
// // Apply Non-Local Means denoising
// let config = NlmConfig::default();
// let denoised = nlm_denoise_1d(&noisy_signal, &config).expect("operation should succeed");
// ```

use crate::error::{SignalError, SignalResult};
use scirs2_core::ndarray::{Array1, Array2, Array3, ArrayView2, Axis};

#[allow(unused_imports)]
/// Configuration for Non-Local Means denoising
#[derive(Debug, Clone)]
pub struct NlmConfig {
    /// Patch size for similarity computation
    pub patch_size: usize,

    /// Search window size around each point
    pub search_window: usize,

    /// Filtering parameter controlling decay of weights
    pub h: f64,

    /// Whether to use fast approximation
    pub fast_mode: bool,

    /// Step size for fast mode (sampling every n-th patch)
    pub step_size: usize,

    /// Whether to apply boundary reflection
    pub boundary: bool,

    /// Whether to use distance weightage in the search window
    pub distance_weighting: bool,
}

impl Default for NlmConfig {
    fn default() -> Self {
        Self {
            patch_size: 7,
            search_window: 21,
            h: 0.4,
            fast_mode: false,
            step_size: 3,
            boundary: true,
            distance_weighting: true,
        }
    }
}

/// Applies Non-Local Means denoising to a 1D signal.
///
/// Non-Local Means compares patches of the signal to find similar regions,
/// then computes a weighted average based on patch similarity.
///
/// # Arguments
/// * `signal` - Noisy input signal
/// * `config` - NLM configuration parameters
///
/// # Returns
/// * The denoised signal
///
/// # Example
/// ```
/// use scirs2_core::ndarray::Array1;
/// use scirs2_signal::nlm::{nlm_denoise_1d, NlmConfig};
///
/// let signal = Array1::from_vec(vec![1.2, 2.3, 3.1, 2.2, 1.3, 0.2, -0.3, -1.1]);
/// let config = NlmConfig::default();
/// let denoised = nlm_denoise_1d(&signal, &config).expect("operation should succeed");
/// ```
pub fn nlm_denoise_1d(signal: &Array1<f64>, config: &NlmConfig) -> SignalResult<Array1<f64>> {
    let image = signal.clone().insert_axis(Axis(0)).insert_axis(Axis(2));
    let sigma = estimate_noise_sigma(signal);
    let result = non_local_means(&image, config, true, sigma * sigma)?;
    Ok(result
        .index_axis_move(Axis(2), 0)
        .index_axis_move(Axis(0), 0))
}

/// Applies Non-Local Means denoising to a 2D image.
///
/// This is an extension of the 1D version that operates on 2D patches
/// and is particularly effective for image denoising.
///
/// # Arguments
/// * `image` - Noisy input image
/// * `config` - NLM configuration parameters
///
/// # Returns
/// * The denoised image
///
/// # Example
/// ```
/// use scirs2_core::ndarray::Array2;
/// use scirs2_signal::nlm::{nlm_denoise_2d, NlmConfig};
///
/// let image = Array2::from_shape_fn((10, 10), |(i, j)| (i + j) as f64 / 20.0);
/// let config = NlmConfig::default();
/// let denoised = nlm_denoise_2d(&image, &config).expect("operation should succeed");
/// ```
pub fn nlm_denoise_2d(image: &Array2<f64>, config: &NlmConfig) -> SignalResult<Array2<f64>> {
    let sigma = estimate_noise_sigma_2d(&image.view());
    let image = image.clone().insert_axis(Axis(2));
    let result = non_local_means(&image, config, false, sigma * sigma)?;
    Ok(result.index_axis_move(Axis(2), 0))
}

/// Fast implementation of Non-Local Means for 2D images using block-matching.
///
/// This implementation accelerates NLM by first grouping similar patches into blocks,
/// then processing each block efficiently.
///
/// # Arguments
/// * `image` - Noisy input image
/// * `config` - NLM configuration parameters
/// * `max_blocks` - Maximum number of similar blocks to use for each reference patch
///
/// # Returns
/// * The denoised image
pub fn nlm_block_matching_2d(
    image: &Array2<f64>,
    config: &NlmConfig,
    max_blocks: usize,
) -> SignalResult<Array2<f64>> {
    let sigma = estimate_noise_sigma_2d(&image.view());
    let (height, width) = image.dim();
    let source = image.clone().insert_axis(Axis(2));
    check(&source, config)?;
    if image.is_empty() {
        return Ok(image.clone());
    }
    let patches = Patches::new(&source, config, false, sigma * sigma);
    // Patches must overlap, and the last ones reach the border
    let step = config.step_size.min(config.patch_size);
    let centres = |n: usize| -> Vec<usize> {
        let mut all: Vec<usize> = (0..n).step_by(step).collect();
        if all.last() != Some(&(n - 1)) {
            all.push(n - 1);
        }
        all
    };
    let (rows, columns) = (centres(height), centres(width));
    let mut similar = vec![Vec::new(); rows.len() * columns.len()];
    for offset in offsets(config, false, 1) {
        let distances = patches.distances(offset);
        for (k, list) in similar.iter_mut().enumerate() {
            let place = (rows[k / columns.len()], columns[k % columns.len()]);
            let weight = patches.weight(distances[place], offset);
            if weight > 0.01 && !patches.value(place, offset, 0).is_nan() {
                list.push((weight, offset));
            }
        }
    }
    let half = (config.patch_size / 2) as isize;
    let mut sums = Array2::<f64>::zeros((height, width));
    let mut counts = Array2::<f64>::zeros((height, width));
    for (k, list) in similar.iter_mut().enumerate() {
        let centre = (rows[k / columns.len()], columns[k % columns.len()]);
        list.sort_by(|a, b| b.0.total_cmp(&a.0));
        list.truncate(max_blocks);
        let own = list.first().map_or(1.0, |first| first.0);
        list.push((own, (0, 0)));
        for i in -half..=half {
            for j in -half..=half {
                let (Some(row), Some(column)) = (
                    centre.0.checked_add_signed(i),
                    centre.1.checked_add_signed(j),
                ) else {
                    continue;
                };
                if row >= height || column >= width {
                    continue;
                }
                let (mut sum, mut total) = (0.0, 0.0);
                for &(weight, offset) in list.iter() {
                    let value = patches.value((row, column), offset, 0);
                    if !value.is_nan() {
                        sum += weight * value;
                        total += weight;
                    }
                }
                // Groups with many members have less noise
                sums[[row, column]] += sum / total * list.len() as f64;
                counts[[row, column]] += list.len() as f64;
            }
        }
    }
    Ok(sums / counts)
}

/// Implements a multi-scale NLM approach for improved denoising.
///
/// This method processes the image at multiple scales to capture both
/// small and large-scale structure, then combines the results.
///
/// # Arguments
/// * `image` - Noisy input image
/// * `config` - NLM configuration parameters
/// * `num_scales` - Number of scales to use (typically 2-3)
///
/// # Returns
/// * The denoised image
pub fn nlm_multiscale_2d(
    image: &Array2<f64>,
    config: &NlmConfig,
    num_scales: usize,
) -> SignalResult<Array2<f64>> {
    let mut scales = vec![image.clone()];
    for _ in 1..num_scales {
        let last = &scales[scales.len() - 1];
        // Coarser images are too small for patches
        if last.nrows().min(last.ncols()) < 2 * config.patch_size {
            break;
        }
        let coarser = halved(last);
        scales.push(coarser);
    }
    let mut coarser: Option<Array2<f64>> = None;
    for scale in scales.iter().rev() {
        let mut found = nlm_denoise_2d(scale, config)?;
        if let Some(coarser) = coarser {
            let correction = coarser - &halved(&found);
            found = found + doubled(&correction, scale.dim());
        }
        coarser = Some(found);
    }
    Ok(coarser.unwrap_or_else(|| image.clone()))
}

/// Color image NLM denoising that preserves color relationships.
///
/// This function applies NLM to color images, taking into account color
/// channel correlations for better denoising.
///
/// # Arguments
/// * `image` - Noisy color image (3D array with last axis being RGB channels)
/// * `config` - NLM configuration parameters
///
/// # Returns
/// * The denoised color image
pub fn nlm_color_image(image: &Array3<f64>, config: &NlmConfig) -> SignalResult<Array3<f64>> {
    let channels = image.dim().2;
    if channels != 3 {
        return Err(SignalError::ValueError(
            "Input must be a 3-channel color image".to_string(),
        ));
    }
    let squares = image.axis_iter(Axis(2)).map(|channel| {
        let sigma = estimate_noise_sigma_2d(&channel);
        sigma * sigma
    });
    let variance = squares.sum::<f64>() / channels as f64;
    non_local_means(image, config, false, variance)
}

fn check(image: &Array3<f64>, config: &NlmConfig) -> SignalResult<()> {
    let message = if config.patch_size < 3 || config.patch_size % 2 == 0 {
        "Patch size must be odd and at least 3"
    } else if config.search_window < config.patch_size {
        "Search window must be at least as large as patch size"
    } else if !(config.h > 0.0 && config.h.is_finite()) {
        "The filtering parameter must be positive"
    } else if config.step_size == 0 {
        "The step size must be positive"
    } else if image.iter().any(|x| !x.is_finite()) {
        "All values must be finite"
    } else {
        return Ok(());
    };
    Err(SignalError::ValueError(message.to_string()))
}

/// Comparison of the patches of an image with the patches at an offset
struct Patches {
    /// The image with a margin, reflected at the border or not a number
    extended: Array3<f64>,
    half_patch: (usize, usize),
    margin: (usize, usize),
    size: (usize, usize),
    noise_variance: f64,
    /// Scale of the differences
    scale: f64,
    /// Variance of the weight for the spatial distance
    spread: Option<f64>,
}

impl Patches {
    /// Signals of one dimension are images with one row and patches of one row (`flat`)
    fn new(image: &Array3<f64>, config: &NlmConfig, flat: bool, noise_variance: f64) -> Self {
        let (height, width, channels) = image.dim();
        let half = (config.patch_size / 2, config.search_window / 2);
        let (half_patch, rows) = if flat {
            ((0, half.0), 0)
        } else {
            ((half.0, half.0), half.0 + half.1)
        };
        let margin = (rows, half.0 + half.1);
        let place = |index: usize, margin: usize, n: usize| {
            if (margin..margin + n).contains(&index) {
                return Some(index - margin);
            }
            // The period of the signal and its reflection is 2 n
            let position = (index + 2 * n * margin.div_ceil(2 * n) - margin) % (2 * n);
            config
                .boundary
                .then_some(position.min(2 * n - 1 - position))
        };
        let extended = Array3::from_shape_fn(
            (height + 2 * margin.0, width + 2 * margin.1, channels),
            |(i, j, c)| match (place(i, margin.0, height), place(j, margin.1, width)) {
                (Some(i), Some(j)) => image[[i, j, c]],
                _ => f64::NAN,
            },
        );
        let sigma = half.1 as f64 / 3.0;
        Self {
            extended,
            half_patch,
            margin,
            size: (height, width),
            noise_variance,
            scale: config.h * config.h * noise_variance * config.patch_size as f64,
            spread: config.distance_weighting.then_some(sigma * sigma),
        }
    }

    /// Mean squares of the differences between the patches of all pixels and those at an offset
    fn distances(&self, offset: (isize, isize)) -> Array2<f64> {
        let (height, width) = self.size;
        let (a, b) = self.half_patch;
        let channels = self.extended.dim().2;
        let corner = (self.margin.0 - a, self.margin.1 - b);
        let moved = (
            corner.0.wrapping_add_signed(offset.0),
            corner.1.wrapping_add_signed(offset.1),
        );
        // Sums over the rows of the patches, and the numbers of pixels for which both values are known
        let mut sums = Array2::<(f64, f64)>::from_elem((height, width + 2 * b), (0.0, 0.0));
        for i in 0..height + 2 * a {
            for j in 0..width + 2 * b {
                let mut difference = 0.0;
                for c in 0..channels {
                    let d = self.extended[[corner.0 + i, corner.1 + j, c]]
                        - self.extended[[moved.0 + i, moved.1 + j, c]];
                    difference += d * d;
                }
                if difference.is_nan() {
                    continue;
                }
                for row in i.saturating_sub(2 * a)..(i + 1).min(height) {
                    let sum = &mut sums[[row, j]];
                    sum.0 += difference;
                    sum.1 += channels as f64;
                }
            }
        }
        Array2::from_shape_fn((height, width), |(i, j)| {
            let (sum, count) = (j..=j + 2 * b)
                .map(|j| sums[[i, j]])
                .fold((0.0, 0.0), |s, t| (s.0 + t.0, s.1 + t.1));
            if count > 0.0 {
                sum / count
            } else {
                f64::INFINITY
            }
        })
    }

    /// Weight of a patch. Equal patches have the mean square 2 sigma^2 because of the noise in both.
    fn weight(&self, distance: f64, offset: (isize, isize)) -> f64 {
        let excess = distance - 2.0 * self.noise_variance;
        let similarity = if excess <= 0.0 {
            1.0
        } else {
            (-excess / self.scale).exp()
        };
        let place = (offset.0 * offset.0 + offset.1 * offset.1) as f64;
        similarity * self.spread.map_or(1.0, |s| (-place / (2.0 * s)).exp())
    }

    fn value(&self, place: (usize, usize), offset: (isize, isize), channel: usize) -> f64 {
        let i = (self.margin.0 + place.0).wrapping_add_signed(offset.0);
        let j = (self.margin.1 + place.1).wrapping_add_signed(offset.1);
        self.extended[[i, j, channel]]
    }
}

/// Offsets in the search window other than (0, 0)
fn offsets(config: &NlmConfig, flat: bool, step: usize) -> Vec<(isize, isize)> {
    let count = (config.search_window / 2 / step) as isize;
    let step = step as isize;
    let rows = if flat { 0 } else { count };
    (-rows..=rows)
        .flat_map(|i| (-count..=count).map(move |j| (step * i, step * j)))
        .filter(|&offset| offset != (0, 0))
        .collect()
}

/// Non-local means of Buades, Coll and Morel (SIAM Multiscale Model. Simul. 4, 490, 2005; weights as in Image
/// Processing On Line 1, 208, 2011): the pixel itself has the weight of the most similar other patch
fn non_local_means(
    image: &Array3<f64>,
    config: &NlmConfig,
    flat: bool,
    noise_variance: f64,
) -> SignalResult<Array3<f64>> {
    check(image, config)?;
    if image.is_empty() {
        return Ok(image.clone());
    }
    let patches = Patches::new(image, config, flat, noise_variance);
    let step = if config.fast_mode {
        config.step_size
    } else {
        1
    };
    let (height, width, channels) = image.dim();
    let mut sums = Array3::<f64>::zeros(image.dim());
    let mut weights = Array2::<f64>::zeros((height, width));
    let mut largest = Array2::<f64>::zeros((height, width));
    for offset in offsets(config, flat, step) {
        for (place, &distance) in patches.distances(offset).indexed_iter() {
            if patches.value(place, offset, 0).is_nan() {
                continue;
            }
            let weight = patches.weight(distance, offset);
            for c in 0..channels {
                sums[[place.0, place.1, c]] += weight * patches.value(place, offset, c);
            }
            weights[place] += weight;
            largest[place] = weight.max(largest[place]);
        }
    }
    Ok(Array3::from_shape_fn(image.dim(), |(i, j, c)| {
        let own = largest[[i, j]];
        // Nothing similar
        if own < 1e-100 {
            return image[[i, j, c]];
        }
        (sums[[i, j, c]] + own * image[[i, j, c]]) / (weights[[i, j]] + own)
    }))
}

/// Helper function to estimate noise standard deviation in a 1D signal
#[allow(dead_code)]
fn estimate_noise_sigma(signal: &Array1<f64>) -> f64 {
    // Use median absolute deviation method for robust estimation

    // Compute first-order differences
    let n = signal.len();
    if n < 2 {
        return 0.0;
    }

    let mut diffs = Vec::with_capacity(n - 1);
    for i in 1..n {
        diffs.push((signal[i] - signal[i - 1]).abs());
    }

    // Sort differences and find median
    diffs.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));

    let median = if diffs.len() % 2 == 0 {
        (diffs[diffs.len() / 2 - 1] + diffs[diffs.len() / 2]) / 2.0
    } else {
        diffs[diffs.len() / 2]
    };

    // Scale factor for Gaussian noise estimation from absolute differences
    // (dividing by sqrt(2) because we used first-order differences)
    median / 0.6745 / std::f64::consts::SQRT_2
}

/// Helper function to estimate noise standard deviation in a 2D image
#[allow(dead_code)]
fn estimate_noise_sigma_2d(image: &ArrayView2<f64>) -> f64 {
    // Use median absolute deviation of Laplacian for robust estimation
    let (height, width) = image.dim();
    if height < 3 || width < 3 {
        return 0.0;
    }

    // Apply discrete Laplacian operator
    let mut laplacian = Vec::new();

    for i in 1..height - 1 {
        for j in 1..width - 1 {
            // 4-connected Laplacian
            let lap_val = 4.0 * image[[i, j]]
                - image[[i + 1, j]]
                - image[[i - 1, j]]
                - image[[i, j + 1]]
                - image[[i, j - 1]];
            laplacian.push(lap_val.abs());
        }
    }

    // Sort values and find median
    laplacian.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));

    let median = if laplacian.len() % 2 == 0 {
        (laplacian[laplacian.len() / 2 - 1] + laplacian[laplacian.len() / 2]) / 2.0
    } else {
        laplacian[laplacian.len() / 2]
    };

    // The Laplacian has 20 = 16 + 4 times the variance of the noise
    median / 0.6745 / 20.0_f64.sqrt()
}

/// Means of squares of 2 x 2 pixels, or of fewer at the end
fn halved(image: &Array2<f64>) -> Array2<f64> {
    let (height, width) = image.dim();
    Array2::from_shape_fn((height.div_ceil(2), width.div_ceil(2)), |(i, j)| {
        let rows = 2 * i..(2 * i + 2).min(height);
        let part = image.slice(s![rows, 2 * j..(2 * j + 2).min(width)]);
        part.sum() / part.len() as f64
    })
}

/// Bilinear interpolation between the centres of the squares of [`halved`]
fn doubled(image: &Array2<f64>, size: (usize, usize)) -> Array2<f64> {
    // The neighbours of a pixel with their weights 3/4 and 1/4
    let neighbours = |i: usize, n: usize| {
        let near = i / 2;
        let other = if i % 2 == 0 {
            near.saturating_sub(1)
        } else {
            (near + 1).min(n - 1)
        };
        [(near, 0.75), (other, 0.25)]
    };
    Array2::from_shape_fn(size, |(i, j)| {
        let mut sum = 0.0;
        for (row, a) in neighbours(i, image.nrows()) {
            for (column, b) in neighbours(j, image.ncols()) {
                sum += a * b * image[[row, column]];
            }
        }
        sum
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::prediction_error::tests::noise;
    use scirs2_core::ndarray::{Array, Dimension};

    fn squares<D: Dimension>(x: &Array<f64, D>) -> f64 {
        x.iter().map(|x| x * x).sum()
    }

    fn steps(n: usize) -> Array1<f64> {
        Array1::from_shape_fn(n, |i| f64::from((5 * i / n) as u32 % 3))
    }

    fn image(height: usize, width: usize) -> (Array2<f64>, Array2<f64>) {
        let clean = Array2::from_shape_fn((height, width), |(i, j)| {
            let inside = i > height / 4 && i < 3 * height / 4 && j > width / 4;
            f64::from(inside) + 0.3 * (i as f64 / 9.0).sin()
        });
        let disturbance = noise(height * width, 5);
        let disturbance = Array2::from_shape_vec((height, width), disturbance).expect("shape");
        (&clean + &disturbance * 0.6, clean)
    }

    /// The definition evaluated with loops in NumPy: sum, sum of squares and some values
    #[test]
    fn values_of_the_definition() {
        let signal = steps(40) + Array1::from(noise(40, 3)) * 0.6;
        let (picture, _) = image(14, 17);
        let plain = NlmConfig {
            patch_size: 3,
            search_window: 7,
            h: 0.6,
            ..NlmConfig::default()
        };
        let mut found = Vec::new();
        for (boundary, distance_weighting, fast_mode) in [
            (true, true, false),
            (false, true, false),
            (true, false, true),
        ] {
            let config = NlmConfig {
                boundary,
                distance_weighting,
                fast_mode,
                step_size: 2,
                ..plain.clone()
            };
            let x = nlm_denoise_1d(&signal, &config).expect("NLM");
            found.extend([squares(&x), x[0], x[9]]);
            let x = nlm_denoise_2d(&picture, &config).expect("NLM");
            found.extend([squares(&x), x[[0, 0]], x[[13, 7]]]);
        }
        for (k, (found, expected)) in found.iter().zip(DEFINITION).enumerate() {
            assert!((found - expected).abs() < 1e-11, "{k} {found} {expected}");
        }
    }

    const DEFINITION: [f64; 18] = [
        43.27854655135367,
        -0.24003843037806225,
        0.982997373980278,
        100.83772768221576,
        -0.11348198785163817,
        0.42604839617265894,
        43.32284581227231,
        -0.23150080154656588,
        0.982997373980278,
        100.75473546450277,
        -0.052894436829725874,
        0.4177710670730566,
        44.88732939531103,
        -0.154399580674509,
        0.9324386791663755,
        103.93190112512085,
        0.03391272703252616,
        0.24478461978030397,
    ];

    #[test]
    fn noise_is_removed() {
        let clean = steps(500);
        let noisy = &clean + &Array1::from(noise(500, 7)) * 0.6;
        let found = nlm_denoise_1d(&noisy, &NlmConfig::default()).expect("NLM");
        let ratio = squares(&(&found - &clean)) / squares(&(&noisy - &clean));
        assert!(ratio < 0.3, "{ratio}");

        let (noisy, clean) = image(50, 43);
        let before = squares(&(&noisy - &clean));
        for (distance_weighting, fast_mode, boundary) in [
            (true, false, true),
            (false, true, true),
            (true, false, false),
        ] {
            let config = NlmConfig {
                distance_weighting,
                fast_mode,
                boundary,
                ..NlmConfig::default()
            };
            let one = nlm_denoise_2d(&noisy, &config).expect("NLM");
            let blocks = nlm_block_matching_2d(&noisy, &config, 40).expect("NLM");
            let scales = nlm_multiscale_2d(&noisy, &config, 3).expect("NLM");
            for (name, x) in [("one", one), ("blocks", blocks), ("scales", scales)] {
                let ratio = squares(&(x - &clean)) / before;
                let limit = if name == "blocks" { 0.4 } else { 0.25 };
                assert!(ratio < limit, "{name} {boundary} {fast_mode} {ratio}");
            }
        }
    }

    #[test]
    fn colours() {
        let (noisy, clean) = image(30, 30);
        let stack = |x: &Array2<f64>, turned: bool| {
            Array3::from_shape_fn((30, 30, 3), |(i, j, c)| {
                if turned {
                    x[[(i + 7 * c) % 30, (j + 11 * c) % 30]]
                } else {
                    x[[i, j]] * (c + 1) as f64
                }
            })
        };
        let disturbance = stack(&(&noisy - &clean), true);
        let clean = stack(&clean, false);
        let noisy = &clean + &disturbance;
        for boundary in [true, false] {
            let config = NlmConfig {
                boundary,
                ..NlmConfig::default()
            };
            let found = nlm_color_image(&noisy, &config).expect("NLM");
            let ratio = squares(&(&found - &clean)) / squares(&disturbance);
            assert!(ratio < 0.25, "{ratio}");
        }
        assert!(nlm_color_image(&Array3::zeros((4, 4, 2)), &NlmConfig::default()).is_err());
    }

    #[test]
    fn without_noise_and_for_small_images_nothing_changes() {
        let signal = steps(50);
        let found = nlm_denoise_1d(&signal, &NlmConfig::default()).expect("NLM");
        assert!(squares(&(&found - &signal)) < 1e-25);
        for size in [(1, 1), (2, 5), (9, 3)] {
            for boundary in [true, false] {
                for patch_size in [3, 7] {
                    let config = NlmConfig {
                        boundary,
                        patch_size,
                        step_size: 20,
                        ..NlmConfig::default()
                    };
                    let image = Array2::from_elem(size, 1.5);
                    for found in [
                        nlm_denoise_2d(&image, &config),
                        nlm_block_matching_2d(&image, &config, 8),
                        nlm_multiscale_2d(&image, &config, 3),
                    ] {
                        assert!(squares(&(found.expect("NLM") - &image)) < 1e-25);
                    }
                    let image = Array3::from_elem((size.0, size.1, 3), 1.5);
                    let found = nlm_color_image(&image, &config).expect("NLM");
                    assert!(squares(&(found - &image)) < 1e-25);
                }
            }
        }
        let even = NlmConfig {
            patch_size: 4,
            ..NlmConfig::default()
        };
        assert!(nlm_color_image(&Array3::zeros((9, 9, 3)), &even).is_err());
    }
}
