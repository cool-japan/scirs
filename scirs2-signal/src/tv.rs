// Total Variation denoising module
//
// This module implements Total Variation (TV) denoising techniques for signal and image
// processing. TV denoising preserves sharp edges while removing noise by minimizing
// the total variation of the signal or image.
//
// The implementation includes:
// - 1D Total Variation denoising (Rudin-Osher-Fatemi model)
// - 2D Total Variation denoising for images
// - Anisotropic and isotropic TV variants
// - Accelerated optimization algorithms
//
// # Example
// ```
// use scirs2_core::ndarray::Array1;
// use scirs2_signal::tv::{tv_denoise_1d, TvConfig};
// use scirs2_core::random::prelude::*;
//
// // Create a test signal with noise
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
// // Apply Total Variation denoising
// let config = TvConfig::default();
// let denoised = tv_denoise_1d(&noisy_signal, 0.5, &config).expect("operation should succeed");
// ```

use crate::error::{SignalError, SignalResult};
use scirs2_core::ndarray::{s, Array, Array1, Array2, Array3, Axis, Dimension};
use std::collections::VecDeque;

#[allow(unused_imports)]
/// Variant of Total Variation regularization
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TvVariant {
    /// Anisotropic TV (uses L1 norm of gradients)
    Anisotropic,

    /// Isotropic TV (uses L2 norm of gradients)
    Isotropic,
}

/// Configuration for Total Variation denoising
#[derive(Debug, Clone)]
pub struct TvConfig {
    /// TV variant (anisotropic or isotropic)
    pub variant: TvVariant,

    /// Maximum number of iterations
    pub max_iterations: usize,

    /// Convergence tolerance
    pub tol: f64,

    /// Whether to use accelerated algorithms
    pub accelerated: bool,

    /// Step size of the gradient method relative to the largest safe one (at most 1)
    pub initial_step: f64,

    /// Whether the accelerated method restarts its momentum when the objective increases
    pub adaptive_step: bool,
}

impl Default for TvConfig {
    fn default() -> Self {
        Self {
            variant: TvVariant::Isotropic,
            max_iterations: 200,
            tol: 1e-4,
            accelerated: true,
            initial_step: 1.0,
            adaptive_step: true,
        }
    }
}

fn check(values: impl IntoIterator<Item = f64>, weight: f64) -> SignalResult<()> {
    if !(weight > 0.0 && weight.is_finite()) {
        return Err(SignalError::ValueError(
            "Regularization weight must be positive".to_string(),
        ));
    }
    if values.into_iter().any(|x| !x.is_finite()) {
        return Err(SignalError::ValueError(
            "All values must be finite".to_string(),
        ));
    }
    Ok(())
}

/// Applies Total Variation denoising to a 1D signal.
///
/// TV denoising preserves sharp edges while removing noise by minimizing
/// `sum((x - signal)^2) / 2 + weight * sum(|x[i + 1] - x[i]|)`. In one dimension the minimum is computed exactly with
/// the "taut string" (Davies and Kovac, Ann. Stat. 29, 1, 2001), so that the settings of the iteration in `_config`
/// have no influence.
///
/// # Arguments
/// * `signal` - Noisy input signal
/// * `weight` - Regularization weight (higher values = more smoothing)
/// * `_config` - TV configuration parameters
///
/// # Returns
/// * The denoised signal
///
/// # Example
/// ```
/// use scirs2_core::ndarray::Array1;
/// use scirs2_signal::tv::{tv_denoise_1d, TvConfig};
///
/// let signal = Array1::from_vec(vec![1.0, 1.0, 1.0, 5.0, 5.0, 5.0]);
/// let denoised = tv_denoise_1d(&signal, 0.3, &TvConfig::default()).expect("operation should succeed");
/// // Both levels come nearer by weight / 3
/// assert!((denoised[0] - 1.1).abs() < 1e-12 && (denoised[5] - 4.9).abs() < 1e-12);
/// ```
pub fn tv_denoise_1d(
    signal: &Array1<f64>,
    weight: f64,
    _config: &TvConfig,
) -> SignalResult<Array1<f64>> {
    check(signal.iter().copied(), weight)?;
    let n = signal.len();
    if n < 2 {
        return Ok(signal.clone());
    }
    // The result is the slope of the shortest path from (0, 0) to (n, sum) within `weight` around the cumulative
    // sum. Behind the last certain point, one chain is the convex lower envelope of the upper limits, the other one
    // the concave upper envelope of the lower limits.
    let slope = |a: (usize, f64), b: (usize, f64)| (b.1 - a.1) / (b.0 - a.0) as f64;
    let mut result = Array1::zeros(n);
    let mut anchor = (0, 0.0);
    let (mut upper, mut lower) = (VecDeque::new(), VecDeque::new());
    let mut sum = 0.0;
    for k in 1..=n {
        sum += signal[k - 1];
        let room = if k < n { weight } else { 0.0 };
        for side in [1.0, -1.0] {
            let point = (k, sum + side * room);
            let (own, other) = if side > 0.0 {
                (&mut upper, &mut lower)
            } else {
                (&mut lower, &mut upper)
            };
            while let Some(&last) = own.back() {
                let before = if own.len() > 1 {
                    own[own.len() - 2]
                } else {
                    anchor
                };
                if side * (slope(before, last) - slope(last, point)) < 0.0 {
                    break;
                }
                own.pop_back();
            }
            // The path bends around the points of the other chain that the new limit has passed
            while own.is_empty() {
                let Some(&corner) = other.front() else {
                    break;
                };
                if side * (slope(anchor, corner) - slope(anchor, point)) < 0.0 || corner.0 >= k {
                    break;
                }
                let level = slope(anchor, corner);
                result.slice_mut(s![anchor.0..corner.0]).fill(level);
                anchor = corner;
                other.pop_front();
            }
            own.push_back(point);
        }
    }
    // Both limits are equal at the end
    let end = (n, sum);
    result.slice_mut(s![anchor.0..]).fill(slope(anchor, end));
    Ok(result)
}

/// Differences to the next row and to the next column, with 0 at the border, for each channel
fn gradient(x: &Array3<f64>) -> [Array3<f64>; 2] {
    let (height, width, _) = x.dim();
    let mut down = Array3::zeros(x.dim());
    let mut right = Array3::zeros(x.dim());
    if height > 1 {
        let difference = &x.slice(s![1.., .., ..]) - &x.slice(s![..-1, .., ..]);
        down.slice_mut(s![..-1, .., ..]).assign(&difference);
    }
    if width > 1 {
        let difference = &x.slice(s![.., 1.., ..]) - &x.slice(s![.., ..-1, ..]);
        right.slice_mut(s![.., ..-1, ..]).assign(&difference);
    }
    [down, right]
}

/// The transpose of [`gradient`]
fn transposed(p: &[Array3<f64>; 2]) -> Array3<f64> {
    let (height, width, _) = p[0].dim();
    let mut x = Array3::zeros(p[0].dim());
    if height > 1 {
        let part = p[0].slice(s![..-1, .., ..]);
        x.slice_mut(s![1.., .., ..]).scaled_add(1.0, &part);
        x.slice_mut(s![..-1, .., ..]).scaled_add(-1.0, &part);
    }
    if width > 1 {
        let part = p[1].slice(s![.., ..-1, ..]);
        x.slice_mut(s![.., 1.., ..]).scaled_add(1.0, &part);
        x.slice_mut(s![.., ..-1, ..]).scaled_add(-1.0, &part);
    }
    x
}

/// Total variation: sizes of the differences, for all channels of a pixel together in the isotropic case
fn variation(p: &[Array3<f64>; 2], variant: TvVariant) -> f64 {
    match variant {
        TvVariant::Anisotropic => p.iter().flatten().map(|d| d.abs()).sum(),
        TvVariant::Isotropic => {
            let squares = p[0].mapv(|d| d * d) + p[1].mapv(|d| d * d);
            squares.sum_axis(Axis(2)).iter().map(|s| s.sqrt()).sum()
        }
    }
}

/// Projection to the dual variables whose sizes are at most `limit`
fn project(p: &mut [Array3<f64>; 2], limit: f64, variant: TvVariant) {
    match variant {
        TvVariant::Anisotropic => {
            for part in p {
                part.mapv_inplace(|d| d.clamp(-limit, limit));
            }
        }
        TvVariant::Isotropic => {
            let squares = p[0].mapv(|d| d * d) + p[1].mapv(|d| d * d);
            for (place, square) in squares.sum_axis(Axis(2)).indexed_iter() {
                let size = square.sqrt();
                if size > limit {
                    for part in p.iter_mut() {
                        part.slice_mut(s![place.0, place.1, ..])
                            .mapv_inplace(|d| d * limit / size);
                    }
                }
            }
        }
    }
}

/// Minimum of `|x - image|^2 / 2 + weight TV(x)` by projected gradients of the dual problem
///
/// With acceleration this is the "fast gradient projection" of Beck and Teboulle (IEEE Trans. Image Process. 18, 2419,
/// 2009). The iteration stops when the gap between the primal and the dual function shows that the relative error
/// of `x` is below the tolerance.
fn minimize(image: &Array3<f64>, weight: f64, config: &TvConfig) -> SignalResult<Array3<f64>> {
    check(image.iter().copied(), weight)?;
    if !(config.initial_step > 0.0 && config.initial_step <= 1.0) {
        return Err(SignalError::ValueError(
            "The initial step must be positive and at most 1".to_string(),
        ));
    }
    // The squared norm of the gradient is below 8
    let step = config.initial_step / 8.0;
    let size = image.iter().map(|x| x * x).sum::<f64>().sqrt();
    let mut p = [
        Array3::<f64>::zeros(image.dim()),
        Array3::zeros(image.dim()),
    ];
    let mut extrapolated = p.clone();
    let mut momentum = 1.0_f64;
    let mut dual = f64::INFINITY;
    for _ in 0..config.max_iterations {
        let slopes = gradient(&(image - &transposed(&extrapolated)));
        let mut next = [
            &extrapolated[0] + &(&slopes[0] * step),
            &extrapolated[1] + &(&slopes[1] * step),
        ];
        project(&mut next, weight, config.variant);
        let x = image - &transposed(&next);
        let value = 0.5 * x.iter().map(|x| x * x).sum::<f64>();
        let slopes = gradient(&x);
        let inner: f64 = (0..2).map(|k| (&slopes[k] * &next[k]).sum()).sum();
        let gap = weight * variation(&slopes, config.variant) - inner;
        if config.accelerated {
            if config.adaptive_step && value > dual {
                // The momentum points to the wrong side (O'Donoghue and Candes, 2015)
                momentum = 1.0;
            }
            let following = 0.5 * (1.0 + (1.0 + 4.0 * momentum * momentum).sqrt());
            let factor = (momentum - 1.0) / following;
            momentum = following;
            for k in 0..2 {
                extrapolated[k] = &next[k] + &((&next[k] - &p[k]) * factor);
            }
        } else {
            extrapolated = next.clone();
        }
        dual = value;
        p = next;
        // |x - minimum|^2 <= 2 gap
        if (2.0 * gap.max(0.0)).sqrt() <= config.tol * size {
            break;
        }
    }
    Ok(image - &transposed(&p))
}

/// Applies Total Variation denoising to a 2D image.
///
/// The algorithm minimizes `sum((x - image)^2) / 2 + weight * TV(x)`, where the total variation is the sum of the
/// magnitudes of the gradient (isotropic) or of the absolute differences (anisotropic).
///
/// # Arguments
/// * `image` - Noisy input image
/// * `weight` - Regularization weight (higher values = more smoothing)
/// * `config` - TV configuration parameters
///
/// # Returns
/// * The denoised image
///
/// # Example
/// ```
/// use scirs2_core::ndarray::Array2;
/// use scirs2_signal::tv::{tv_denoise_2d, TvConfig};
///
/// let image = Array2::from_shape_fn((16, 16), |(i, j)| if i < 8 && j < 8 { 1.0 } else { 0.0 });
/// let denoised = tv_denoise_2d(&image, 0.1, &TvConfig::default()).expect("operation should succeed");
/// assert_eq!(denoised.dim(), (16, 16));
/// ```
pub fn tv_denoise_2d(
    image: &Array2<f64>,
    weight: f64,
    config: &TvConfig,
) -> SignalResult<Array2<f64>> {
    let result = minimize(&image.clone().insert_axis(Axis(2)), weight, config)?;
    Ok(result.index_axis_move(Axis(2), 0))
}

/// Applies Total Variation denoising to a color image.
///
/// # Arguments
/// * `image` - Noisy input color image (height × width × channels)
/// * `weight` - Regularization weight
/// * `config` - TV configuration parameters
/// * `vectorial` - Whether the gradient of a pixel is the one of all channels together (isotropic variant), so that
///   edges stay at the same place in all channels; otherwise each channel is denoised by itself
///
/// # Returns
/// * The denoised color image
pub fn tv_denoise_color(
    image: &Array3<f64>,
    weight: f64,
    config: &TvConfig,
    vectorial: bool,
) -> SignalResult<Array3<f64>> {
    if vectorial {
        return minimize(image, weight, config);
    }
    let mut result = Array3::zeros(image.dim());
    for (channel, mut target) in image.axis_iter(Axis(2)).zip(result.axis_iter_mut(Axis(2))) {
        target.assign(&tv_denoise_2d(&channel.to_owned(), weight, config)?);
    }
    Ok(result)
}

/// Iterates `v += f - u` after the denoising `u` of `f + v`, and returns the last `u`
fn bregman<D: Dimension>(
    signal: &Array<f64, D>,
    num_iter: usize,
    denoise: impl Fn(&Array<f64, D>) -> SignalResult<Array<f64, D>>,
) -> SignalResult<Array<f64, D>> {
    let mut rest = Array::<f64, D>::zeros(signal.raw_dim());
    let mut result = signal.clone();
    for _ in 0..num_iter {
        result = denoise(&(signal + &rest))?;
        rest = rest + signal - &result;
    }
    Ok(result)
}

/// Iterative Total Variation regularization using Bregman iterations in 1D.
///
/// What was removed is added to the signal before it is denoised again, which gives back the contrast that a
/// single step takes away (Osher et al., Multiscale Model. Simul. 4, 460, 2005). One iteration is
/// [`tv_denoise_1d`]. With more iterations the result comes nearer to the noisy signal: `weight` must be large, and
/// the iteration should stop when the deviation from the signal is the one of the noise.
///
/// # Arguments
/// * `signal` - Noisy input signal
/// * `weight` - Initial regularization weight
/// * `num_iter` - Number of Bregman iterations
/// * `config` - TV configuration parameters
///
/// # Returns
/// * The denoised signal
pub fn tv_bregman_1d(
    signal: &Array1<f64>,
    weight: f64,
    num_iter: usize,
    config: &TvConfig,
) -> SignalResult<Array1<f64>> {
    bregman(signal, num_iter, |x| tv_denoise_1d(x, weight, config))
}

/// Iterative Total Variation regularization using Bregman iterations in 2D.
///
/// See [`tv_bregman_1d`].
///
/// # Arguments
/// * `image` - Noisy input image
/// * `weight` - Initial regularization weight
/// * `num_iter` - Number of Bregman iterations
/// * `config` - TV configuration parameters
///
/// # Returns
/// * The denoised image
pub fn tv_bregman_2d(
    image: &Array2<f64>,
    weight: f64,
    num_iter: usize,
    config: &TvConfig,
) -> SignalResult<Array2<f64>> {
    bregman(image, num_iter, |x| tv_denoise_2d(x, weight, config))
}

/// Implements sparse regularization with Total Variation for inpainting.
///
/// This function can restore missing pixels in an image by combining
/// data fidelity on known pixels with TV regularization: it minimizes the sum of `(x - image)^2 / 2` over the known
/// pixels plus `weight * TV(x)` (Chan and Shen, SIAM J. Appl. Math. 62, 1019, 2002). For a small weight the
/// known pixels hardly change.
///
/// # Arguments
/// * `image` - Image with missing data (NaN values indicate missing pixels)
/// * `weight` - Regularization weight
/// * `config` - TV configuration parameters
///
/// # Returns
/// * The inpainted image
pub fn tv_inpaint(
    image: &Array2<f64>,
    weight: f64,
    config: &TvConfig,
) -> SignalResult<Array2<f64>> {
    let known: Vec<f64> = image.iter().copied().filter(|x| !x.is_nan()).collect();
    check(known.iter().copied(), weight)?;
    if known.is_empty() {
        return Err(SignalError::ValueError(
            "All pixels are missing".to_string(),
        ));
    }
    let (height, width) = image.dim();
    let neighbours = |i: usize, j: usize| {
        let rows = [(i.wrapping_sub(1), j), (i + 1, j)];
        let columns = [(i, j.wrapping_sub(1)), (i, j + 1)];
        let all = rows.into_iter().chain(columns);
        all.filter(move |&(i, j)| i < height && j < width)
    };
    // Start: each layer of a gap is the mean of its neighbours that have a value
    let mut x = image.clone();
    loop {
        let previous = x.clone();
        let mut missing = false;
        for (place, value) in x.indexed_iter_mut().filter(|(_, v)| v.is_nan()) {
            let (sum, count) = neighbours(place.0, place.1)
                .map(|place| previous[place])
                .filter(|v| !v.is_nan())
                .fold((0.0, 0), |(sum, count), v| (sum + v, count + 1));
            if count > 0 {
                *value = sum / f64::from(count);
            } else {
                missing = true;
            }
        }
        if !missing {
            break;
        }
    }
    let (low, high) = known
        .iter()
        .fold((f64::INFINITY, f64::NEG_INFINITY), |(l, h), x| {
            (l.min(*x), h.max(*x))
        });
    if high <= low {
        return Ok(x);
    }
    // Primal-dual method (Chambolle and Pock, J. Math. Imaging Vis. 40, 120, 2011) with steps for changes of the
    // size of the contrast and dual variables of the size of the weight
    let size = image.len() as f64;
    let mut x = x.insert_axis(Axis(2));
    let primal_step = 0.1 * (high - low) / weight;
    let dual_step = 1.0 / (8.0 * primal_step);
    let mut p = [Array3::<f64>::zeros(x.dim()), Array3::zeros(x.dim())];
    let mut extrapolated = x.clone();
    for _ in 0..config.max_iterations {
        let slopes = gradient(&extrapolated);
        let old = p.clone();
        for k in 0..2 {
            p[k].scaled_add(dual_step, &slopes[k]);
        }
        project(&mut p, weight, config.variant);
        let mut next = &x - &(transposed(&p) * primal_step);
        for ((i, j), value) in image.indexed_iter().filter(|(_, v)| !v.is_nan()) {
            let old = next[[i, j, 0]];
            next[[i, j, 0]] = (old + primal_step * value) / (1.0 + primal_step);
        }
        let distance = |a: &Array3<f64>, b: &Array3<f64>| {
            ((a - b).iter().map(|d| d * d).sum::<f64>() / size).sqrt()
        };
        let change = distance(&next, &x) / (high - low)
            + (distance(&p[0], &old[0]) + distance(&p[1], &old[1])) / weight;
        extrapolated = &next * 2.0 - &x;
        x = next;
        if change <= 0.1 * config.tol {
            break;
        }
    }
    Ok(x.index_axis_move(Axis(2), 0))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::prediction_error::tests::noise;

    fn steps(n: usize) -> Array1<f64> {
        Array1::from_shape_fn(n, |i| match 5 * i / n {
            0 => 0.0,
            1 => 2.0,
            2 => -1.0,
            3 => 0.5,
            _ => 3.0,
        })
    }

    fn squares<D: Dimension>(x: &Array<f64, D>) -> f64 {
        x.iter().map(|x| x * x).sum()
    }

    fn precise(variant: TvVariant, accelerated: bool, max_iterations: usize) -> TvConfig {
        TvConfig {
            variant,
            accelerated,
            max_iterations,
            tol: 1e-7,
            ..TvConfig::default()
        }
    }

    /// The cumulative sums of `signal - x` stay within the weight, and reach it where `x` changes
    #[test]
    fn exact_minimum_in_one_dimension() {
        for (n, weight) in [
            (2, 0.1),
            (3, 10.0),
            (50, 0.2),
            (500, 0.3),
            (500, 2.0),
            (2000, 50.0),
        ] {
            for seed in [3, 4, 5] {
                let signal = steps(n) + Array1::from(noise(n, seed));
                let x = tv_denoise_1d(&signal, weight, &TvConfig::default()).expect("TV");
                let mut sum = 0.0;
                for i in 0..n {
                    sum += signal[i] - x[i];
                    assert!(sum.abs() <= weight + 1e-9, "{n} {i} {sum}");
                    if i + 1 < n && (x[i + 1] - x[i]).abs() > 1e-9 {
                        let expected = -weight * (x[i + 1] - x[i]).signum();
                        assert!((sum - expected).abs() < 1e-9, "{n} {i} {sum}");
                    }
                }
                assert!(sum.abs() < 1e-9);
            }
        }
        let signal = steps(500) + Array1::from(noise(500, 3));
        let x = tv_denoise_1d(&signal, 1.0, &TvConfig::default()).expect("TV");
        assert!(squares(&(&x - &steps(500))) < 0.1 * squares(&(&signal - &steps(500))));
    }

    fn image(channels: usize) -> (Array3<f64>, Array3<f64>) {
        let clean = Array3::from_shape_fn((24, 30, channels), |(i, j, c)| {
            let inside = (6..16).contains(&i) && (8..25).contains(&j);
            if inside {
                1.0 + c as f64
            } else {
                0.2
            }
        });
        let size = 24 * 30 * channels;
        let disturbance = Array3::from_shape_vec(clean.dim(), noise(size, 17)).expect("shape");
        (&clean + &disturbance, clean)
    }

    /// Minima by the primal-dual method with 20000 steps in NumPy
    #[test]
    fn minimum_in_two_dimensions() {
        let value = |x: &Array3<f64>, y: &Array3<f64>, weight: f64, variant| {
            0.5 * squares(&(x - y)) + weight * variation(&gradient(x), variant)
        };
        for (k, variant) in [TvVariant::Isotropic, TvVariant::Anisotropic]
            .into_iter()
            .enumerate()
        {
            for (channels, minimum) in [(1, MINIMA[2 * k]), (3, MINIMA[2 * k + 1])] {
                let (noisy, clean) = image(channels);
                for (accelerated, iterations, limit) in [(true, 1000, 1e-4), (false, 1000, 1e-3)] {
                    let config = precise(variant, accelerated, iterations);
                    let x = tv_denoise_color(&noisy, 0.3, &config, true).expect("TV");
                    let found = value(&x, &noisy, 0.3, variant);
                    assert!(
                        (found / minimum - 1.0).abs() < limit,
                        "{variant:?} {found} {minimum}"
                    );
                }
                let config = TvConfig {
                    variant,
                    ..TvConfig::default()
                };
                let x = tv_denoise_color(&noisy, 0.3, &config, true).expect("TV");
                assert!((value(&x, &noisy, 0.3, variant) / minimum - 1.0).abs() < 1e-3);
                let ratio = squares(&(&x - &clean)) / squares(&(&noisy - &clean));
                assert!(ratio < 0.2, "{ratio}");
                let each = tv_denoise_color(&noisy, 0.3, &config, false).expect("TV");
                let first = noisy.index_axis(Axis(2), 0).to_owned();
                let first = tv_denoise_2d(&first, 0.3, &config).expect("TV");
                assert_eq!(each.index_axis(Axis(2), 0), first);
            }
        }
    }

    const MINIMA: [f64; 4] = [
        41.89708347785613,
        136.28565843286347,
        43.088639308060024,
        172.46735739645604,
    ];

    #[test]
    fn bregman_iterations_restore_the_contrast() {
        let clean = steps(200);
        let signal = &clean + &Array1::from(noise(200, 3));
        let config = TvConfig::default();
        let run = |count| tv_bregman_1d(&signal, 10.0, count, &config).expect("TV");
        assert_eq!(run(1), tv_denoise_1d(&signal, 10.0, &config).expect("TV"));
        let error = |x: &Array1<f64>| squares(&(x - &clean));
        assert!(error(&run(4)) < 0.1 * error(&run(1)));
        assert!(
            error(&run(4)) < 0.15 * error(&signal),
            "{}",
            error(&run(4)) / error(&signal)
        );
        let (noisy, clean) = image(1);
        let (noisy, clean) = (
            noisy.index_axis_move(Axis(2), 0),
            clean.index_axis_move(Axis(2), 0),
        );
        let config = precise(TvVariant::Isotropic, true, 1000);
        let found = tv_bregman_2d(&noisy, 2.0, 3, &config).expect("TV");
        assert!(squares(&(&found - &clean)) < 0.15 * squares(&(&noisy - &clean)));
    }

    #[test]
    fn gaps_are_filled() {
        let clean = Array2::from_shape_fn((30, 30), |(_, j)| if j < 14 { 1.0 } else { 4.0 });
        let mut image = clean.clone();
        // The edge goes on through a gap that is less wide than the edge is long
        image.slice_mut(s![12..17, 8..20]).fill(f64::NAN);
        image.slice_mut(s![.., 27]).fill(f64::NAN);
        for variant in [TvVariant::Isotropic, TvVariant::Anisotropic] {
            let config = precise(variant, true, 5000);
            let found = tv_inpaint(&image, 1e-3, &config).expect("TV");
            let largest = (&found - &clean)
                .iter()
                .fold(0.0, |m: f64, d| m.max(d.abs()));
            assert!(largest < 0.02, "{variant:?} {largest}");
        }
        let empty = Array2::from_elem((3, 3), f64::NAN);
        assert!(tv_inpaint(&empty, 0.1, &TvConfig::default()).is_err());
    }
}
