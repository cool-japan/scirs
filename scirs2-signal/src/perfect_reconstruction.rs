//! Filter banks with maximal decimation that give their input back exactly
//!
//! All banks here are given by their analysis filters `h_k` and synthesis filters `g_k` of the same
//! length `L`: `y_k[i] = sum_j h_k[j] x[i M - j]` and `x[n - (L - 1)] = sum_k sum_i y_k[i] g_k[n - i M]`.
//! In a paraunitary (orthogonal) bank, `g_k` is `h_k` read backwards, and the subbands have the energy of
//! the signal.
//!
//! References: H. S. Malvar, Signal Processing with Lapped Transforms, Artech House 1992;
//! P. P. Vaidyanathan, Multirate Systems and Filter Banks, Prentice Hall 1993, chapters 5 and 8;
//! R. D. Koilpillai and P. P. Vaidyanathan, Cosine-modulated FIR filter banks satisfying perfect
//! reconstruction, IEEE Trans. Signal Processing 40 (1992) 770-783.

use crate::error::{SignalError, SignalResult};
use scirs2_core::ndarray::{s, Array2, ArrayView1};
use scirs2_core::numeric::Complex64;
use std::f64::consts::{FRAC_1_SQRT_2, PI};

/// Analysis and synthesis filters, one filter per row
pub(crate) type FilterPair = (Array2<f64>, Array2<f64>);

/// Paraunitary bank: the synthesis filters are the analysis filters read backwards
fn paraunitary(analysis: Array2<f64>) -> FilterPair {
    let synthesis = analysis.slice(s![.., ..;-1]).to_owned();
    (analysis, synthesis)
}

/// The filters followed by zeros
fn padded(filters: Array2<f64>, length: usize) -> Array2<f64> {
    let mut result = Array2::zeros((filters.nrows(), length));
    result.slice_mut(s![.., ..filters.ncols()]).assign(&filters);
    result
}

fn check_length(length: usize, channels: usize) -> SignalResult<()> {
    if channels < 2 {
        return Err(SignalError::ValueError(
            "Number of channels must be at least 2".to_string(),
        ));
    }
    if length < channels {
        return Err(SignalError::ValueError(format!(
            "Filters of length {length} are too short for {channels} channels: perfect reconstruction \
             needs at least one coefficient per channel"
        )));
    }
    Ok(())
}

/// Pair of polynomials with `|A|^2 + |C|^2 = 1` on the unit circle that is nearest to a given pair
///
/// Such a pair is a cascade of rotations and delays. The scalar product with the given pair is linear in
/// the cosine and the sine of each angle, so that the best angle for fixed others is known exactly.
fn nearest_complementary_pair(target: (&[f64], &[f64])) -> (Vec<f64>, Vec<f64>) {
    let size = target.0.len();
    let cascade = |angles: &[f64]| {
        let (mut a, mut c) = (vec![0.0; size], vec![0.0; size]);
        a[0] = 1.0;
        for (stage, angle) in angles.iter().enumerate() {
            if stage > 0 {
                c.rotate_right(1);
            }
            let (sin, cos) = angle.sin_cos();
            for (a, c) in a.iter_mut().zip(&mut c) {
                (*a, *c) = (cos * *a - sin * *c, sin * *a + cos * *c);
            }
        }
        (a, c)
    };
    let product = |angles: &[f64]| -> f64 {
        let (a, c) = cascade(angles);
        let dot = |x: &[f64], y: &[f64]| x.iter().zip(y).map(|(x, y)| x * y).sum::<f64>();
        dot(&a, target.0) + dot(&c, target.1)
    };

    // The product can have several maxima. More than 16 starts would not pay: long prototypes are
    // small at their ends, and there the angles hardly matter.
    let mut best = (f64::NEG_INFINITY, vec![0.0; size]);
    for start in 0..1usize << size.min(4) {
        let mut angles: Vec<f64> = (0..size)
            .map(|i| 0.1 + PI / 2.0 * (start >> i.min(63) & 1) as f64)
            .collect();
        let mut value = product(&angles);
        for _ in 0..200 {
            for i in 0..size {
                angles[i] = 0.0;
                let cos = product(&angles);
                angles[i] = PI / 2.0;
                let sin = product(&angles);
                angles[i] = sin.atan2(cos);
            }
            let next = product(&angles);
            let done = next - value <= 1e-15 * next.abs();
            value = next;
            if done {
                break;
            }
        }
        if value > best.0 {
            best = (value, angles);
        }
    }
    cascade(&best.1)
}

/// Paraunitary cosine-modulated bank whose prototype is the nearest one to `prototype`
///
/// Returns the filters and the prototype in use. The filters have the length of `prototype`; if that is
/// not a multiple of `2 channels`, they end with zeros. A prototype of a cosine-modulated bank has to be
/// symmetric, so the symmetric part of the given one is taken.
pub(crate) fn cosine_modulated(
    prototype: &[f64],
    channels: usize,
) -> SignalResult<(FilterPair, Vec<f64>)> {
    let length = prototype.len();
    check_length(length, channels)?;
    if prototype.iter().any(|value| !value.is_finite()) {
        return Err(SignalError::ValueError(
            "The prototype has values that are not finite".to_string(),
        ));
    }
    let (m, overlap) = (channels, length / (2 * channels));
    let angle = |k: usize, n: f64| PI / m as f64 * (n + 0.5) * (k as f64 + 0.5);
    let gain = (2.0 / m as f64).sqrt();

    if overlap == 0 {
        // Too short for overlapping blocks: the discrete cosine transform of type 4
        let filters = Array2::from_shape_fn((m, m), |(k, n)| gain * angle(k, n as f64).cos());
        let mut window = vec![0.0; length];
        window[..m].fill(1.0);
        return Ok((paraunitary(padded(filters, length)), window));
    }

    let size = 2 * overlap * m;
    let center = &prototype[(length - size) / 2..][..size];
    let symmetric: Vec<f64> = (0..size)
        .map(|n| 0.5 * (center[n] + center[size - 1 - n]))
        .collect();
    let mut window = vec![0.0; length];
    for k in 0..m.div_ceil(2) {
        let component = |first: usize| -> Vec<f64> {
            symmetric[first..].iter().step_by(2 * m).copied().collect()
        };
        let (a, c) = if 2 * k + 1 == m {
            // This pair is its own mirror image, and then only one of its coefficients is not 0
            let a = component(k);
            let largest = (0..overlap)
                .max_by(|&i, &j| a[i].abs().total_cmp(&a[j].abs()))
                .unwrap_or(0);
            let mut unit = vec![0.0; overlap];
            unit[largest] = FRAC_1_SQRT_2.copysign(a[largest]);
            (unit.clone(), unit.into_iter().rev().collect())
        } else {
            nearest_complementary_pair((&component(k), &component(k + m)))
        };
        for (j, (a, c)) in a.into_iter().zip(c).enumerate() {
            for (n, value) in [(k + 2 * m * j, a), (k + m + 2 * m * j, c)] {
                window[n] = value;
                window[size - 1 - n] = value;
            }
        }
    }
    let filters = Array2::from_shape_fn((m, length), |(k, n)| {
        gain * window[n] * angle(k, n as f64 + m as f64 / 2.0).cos()
    });
    Ok((paraunitary(filters), window))
}

/// Orthonormal discrete cosine transform of type 2, one basis function per row
fn cosine_basis(size: usize) -> Array2<f64> {
    Array2::from_shape_fn((size, size), |(k, n)| {
        let gain = if k == 0 { 1.0 } else { 2.0 };
        (gain / size as f64).sqrt() * (PI * k as f64 * (n as f64 + 0.5) / size as f64).cos()
    })
}

/// Biorthogonal bank of linear phase: cosines under a window, and their duals under its inverse
///
/// The window is the middle of `prototype`, one value per channel. It must be symmetric for the phases to
/// be linear, and must not have zeros.
pub(crate) fn biorthogonal(prototype: &[f64], channels: usize) -> SignalResult<FilterPair> {
    let length = prototype.len();
    check_length(length, channels)?;
    let window = &prototype[(length - channels) / 2..][..channels];
    let largest = window
        .iter()
        .fold(0.0f64, |max, value| max.max(value.abs()));
    if !largest.is_finite() || window.iter().any(|value| value.abs() <= 1e-8 * largest) {
        return Err(SignalError::ValueError(
            "The middle of the prototype of a biorthogonal bank must not have zeros".to_string(),
        ));
    }
    let basis = cosine_basis(channels);
    let window = ArrayView1::from(window);
    let mut synthesis = Array2::zeros((channels, length));
    synthesis
        .slice_mut(s![.., length - channels..])
        .assign(&(&basis / &window).slice(s![.., ..;-1]));
    Ok((padded(&basis * &window, length), synthesis))
}

/// Paraunitary bank of linear phase
///
/// The lapped orthogonal transform of Malvar with overlapping blocks of `2 channels` samples, or the
/// discrete cosine transform if the number of channels is odd or the length does not allow an overlap.
pub(crate) fn linear_phase(length: usize, channels: usize) -> SignalResult<FilterPair> {
    check_length(length, channels)?;
    let basis = cosine_basis(channels);
    if channels % 2 == 1 || length < 2 * channels {
        return Ok(paraunitary(padded(basis, length)));
    }
    let filters = Array2::from_shape_fn((channels, 2 * channels), |(k, n)| {
        // Even basis functions minus odd ones, continued evenly (even k) or oddly
        let half = |n: usize| 0.5 * (basis[[k - k % 2, n]] - basis[[k - k % 2 + 1, n]]);
        if n < channels {
            half(n)
        } else if k % 2 == 0 {
            half(2 * channels - 1 - n)
        } else {
            -half(2 * channels - 1 - n)
        }
    });
    Ok(paraunitary(padded(filters, length)))
}

/// Paraunitary bank of the sines and cosines of the discrete Fourier transform
///
/// The rows are the constant, then cosine and sine for each frequency, and the alternating function for
/// an even number of channels. Longer windows are not possible: critically sampled banks with such a
/// modulation have no better windows than the rectangular one (Balian-Low).
pub(crate) fn fourier(length: usize, channels: usize) -> SignalResult<FilterPair> {
    check_length(length, channels)?;
    let filters = Array2::from_shape_fn((channels, channels), |(row, n)| {
        let k = row.div_ceil(2);
        let angle = 2.0 * PI * (k * n % channels) as f64 / channels as f64;
        let gain = if k == 0 || 2 * k == channels {
            1.0
        } else {
            2.0
        };
        let value = if row % 2 == 1 || row == 0 {
            angle.cos()
        } else {
            angle.sin()
        };
        (gain / channels as f64).sqrt() * value
    });
    Ok(paraunitary(padded(filters, length)))
}

/// Paraunitary bank of a binary tree of two channels with the given orthogonal lowpass
///
/// Channel `k` holds the frequencies from `k` to `k + 1` in units of the width of a channel.
pub(crate) fn binary_tree(lowpass: &[f64], channels: usize) -> SignalResult<FilterPair> {
    if channels < 2 || !channels.is_power_of_two() {
        return Err(SignalError::ValueError(
            "Tree-structured filter banks require power-of-2 channels".to_string(),
        ));
    }
    let length = lowpass.len();
    let energy: f64 = lowpass.iter().map(|value| value * value).sum();
    let orthogonal = length >= 2
        && length % 2 == 0
        && energy > 0.0
        && (1..length / 2).all(|k| {
            let product: f64 = lowpass
                .iter()
                .zip(&lowpass[2 * k..])
                .map(|(a, b)| a * b)
                .sum();
            product.abs() <= 1e-10 * energy
        });
    if !orthogonal {
        return Err(SignalError::ValueError(
            "The lowpass must have an even length and be orthogonal to its shifts by an even number of \
             samples; no filters of the same length reconstruct the signal otherwise"
                .to_string(),
        ));
    }
    let low: Vec<f64> = lowpass.iter().map(|value| value / energy.sqrt()).collect();
    let high: Vec<f64> = (0..length)
        .map(|n| {
            if n % 2 == 0 {
                low[length - 1 - n]
            } else {
                -low[length - 1 - n]
            }
        })
        .collect();

    // Filters of the first levels, in the order of their frequencies. A filter behind a decimation by D
    // acts as if its coefficients were D samples apart, and it sees the bands with an odd number with
    // their frequencies turned round.
    let mut filters = vec![vec![1.0]];
    let mut distance = 1;
    while filters.len() < channels {
        filters = filters
            .iter()
            .enumerate()
            .flat_map(|(band, filter)| {
                let pair = if band % 2 == 0 {
                    [&low, &high]
                } else {
                    [&high, &low]
                };
                pair.map(|next| {
                    let mut product = vec![0.0; filter.len() + distance * (length - 1)];
                    for (i, a) in filter.iter().enumerate() {
                        for (j, b) in next.iter().enumerate() {
                            product[i + distance * j] += a * b;
                        }
                    }
                    product
                })
            })
            .collect();
        distance *= 2;
    }
    Ok(paraunitary(Array2::from_shape_fn(
        (channels, filters[0].len()),
        |(k, n)| filters[k][n],
    )))
}

fn response(filter: ArrayView1<f64>, omega: f64) -> Complex64 {
    let terms = filter.iter().enumerate();
    terms
        .map(|(n, c)| Complex64::from_polar(*c, -omega * n as f64))
        .sum()
}

/// Distortions of a filter bank, the largest ones over all frequencies
#[derive(Debug, Clone, Copy, Default)]
pub(crate) struct Distortions {
    /// Root of the summed squares of the gains from all other frequencies to one frequency
    pub aliasing: f64,
    /// Difference between the gain of the whole bank and 1
    pub amplitude: f64,
    /// Largest gain from another frequency in a single channel, before the channels cancel each other
    pub imaging: f64,
}

/// Aliasing and distortion functions of a bank (Vaidyanathan 1993, section 5.4)
pub(crate) fn distortions(
    analysis: &Array2<f64>,
    synthesis: &Array2<f64>,
    decimation: usize,
) -> Distortions {
    const FREQUENCIES: usize = 256;
    let mut result = Distortions::default();
    for i in 0..=FREQUENCIES {
        let omega = PI * i as f64 / FREQUENCIES as f64;
        let mut aliasing = 0.0;
        for shift in 0..decimation {
            let source = omega - 2.0 * PI * shift as f64 / decimation as f64;
            let mut total = Complex64::new(0.0, 0.0);
            for (h, g) in analysis.outer_iter().zip(synthesis.outer_iter()) {
                let gain = response(h, source) * response(g, omega) / decimation as f64;
                if shift > 0 {
                    result.imaging = result.imaging.max(gain.norm());
                }
                total += gain;
            }
            if shift == 0 {
                result.amplitude = result.amplitude.max((total.norm() - 1.0).abs());
            } else {
                aliasing += total.norm_sqr();
            }
        }
        result.aliasing = result.aliasing.max(aliasing.sqrt());
    }
    result
}

/// Smallest attenuation in dB of a channel, relative to its largest gain, at frequencies that are more
/// than one and a half channels away from that of the largest gain
pub(crate) fn stopband_attenuation(filters: &Array2<f64>) -> f64 {
    const FREQUENCIES: usize = 512;
    let distance = 3 * FREQUENCIES / (2 * filters.nrows());
    filters
        .outer_iter()
        .map(|filter| {
            let gains: Vec<f64> = (0..=FREQUENCIES)
                .map(|i| response(filter, PI * i as f64 / FREQUENCIES as f64).norm())
                .collect();
            let peak = (0..gains.len())
                .max_by(|&i, &j| gains[i].total_cmp(&gains[j]))
                .unwrap_or(0);
            let stop = gains.iter().enumerate();
            let largest = stop
                .filter(|(i, _)| i.abs_diff(peak) > distance)
                .fold(0.0f64, |max, (_, gain)| max.max(*gain));
            20.0 * (gains[peak] / largest).log10()
        })
        .fold(f64::INFINITY, f64::min)
}

/// Subbands `sum_j h_k[j] x[i decimation - j]` of a signal between zeros, long enough to have all of it
pub(crate) fn analyse(analysis: &Array2<f64>, x: &[f64], decimation: usize) -> Vec<Vec<f64>> {
    let count = match x.len() {
        0 => 0,
        n => (n + analysis.ncols() - 1).div_ceil(decimation),
    };
    let band = |h: ArrayView1<f64>| {
        let sample = |i: usize| {
            let first = (i * decimation + 1).saturating_sub(x.len());
            let last = (i * decimation + 1).min(h.len());
            (first..last).map(|j| h[j] * x[i * decimation - j]).sum()
        };
        (0..count).map(sample).collect()
    };
    analysis.outer_iter().map(band).collect()
}

/// Inverse of [`analyse`], without the delay of the bank
///
/// Every subband value stands for `decimation` samples, so the signal can be followed by zeros.
pub(crate) fn synthesise(
    synthesis: &Array2<f64>,
    subbands: &[ArrayView1<f64>],
    decimation: usize,
) -> Vec<f64> {
    let count = subbands.iter().map(|band| band.len()).max().unwrap_or(0);
    let delay = synthesis.ncols() - 1;
    let mut x = vec![0.0; count * decimation];
    for (g, band) in synthesis.outer_iter().zip(subbands) {
        for (i, value) in band.iter().enumerate() {
            let first = delay.saturating_sub(i * decimation);
            for (j, g) in g.iter().enumerate().skip(first) {
                if let Some(x) = x.get_mut(i * decimation + j - delay) {
                    *x += value * g;
                }
            }
        }
    }
    x
}

/// Subbands of a periodic signal, whose length is a multiple of `decimation`
pub(crate) fn analyse_periodic(
    analysis: &Array2<f64>,
    x: &[f64],
    decimation: usize,
) -> Vec<Vec<f64>> {
    let n = x.len();
    let band = |h: ArrayView1<f64>| {
        let sample = |i: usize| {
            let terms = h.iter().enumerate();
            terms
                .map(|(j, h)| h * x[(i * decimation + n - j % n) % n])
                .sum()
        };
        (0..n / decimation).map(sample).collect()
    };
    analysis.outer_iter().map(band).collect()
}

/// Inverse of [`analyse_periodic`], without the delay of the bank
pub(crate) fn synthesise_periodic(
    synthesis: &Array2<f64>,
    subbands: &[ArrayView1<f64>],
    decimation: usize,
) -> Vec<f64> {
    let n = subbands.first().map_or(0, |band| band.len()) * decimation;
    let mut x = vec![0.0; n];
    if n == 0 {
        return x;
    }
    let advance = n - (synthesis.ncols() - 1) % n;
    for (g, band) in synthesis.outer_iter().zip(subbands) {
        for (i, value) in band.iter().enumerate() {
            for (j, g) in g.iter().enumerate() {
                x[(i * decimation + j + advance) % n] += value * g;
            }
        }
    }
    x
}
