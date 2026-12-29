// FIR (Finite Impulse Response) filter design functions
//
// This module provides comprehensive FIR filter design capabilities including
// window-based design (firwin) and optimal equiripple design (Parks-McClellan/Remez).
// FIR filters offer linear phase response and guaranteed stability.

use super::common::validation::validate_cutoff_frequency;
use crate::error::{SignalError, SignalResult};
use scirs2_core::numeric::{Float, NumCast};
use std::fmt::Debug;

#[allow(unused_imports)]
/// FIR filter design using window method
///
/// Designs a linear phase FIR filter using the window method. The filter
/// is obtained by truncating and windowing the ideal impulse response.
///
/// # Arguments
///
/// * `numtaps` - Number of filter taps (filter order + 1)
/// * `cutoff` - Cutoff frequency (normalized from 0 to 1, where 1 is Nyquist frequency)
/// * `window` - Window function name ("hamming", "hann", "blackman", "kaiser", etc.)
/// * `pass_zero` - If true, the filter is lowpass; if false, highpass (odd `numtaps` only)
///
/// # Returns
///
/// * Filter coefficients as a vector
///
/// # Examples
///
/// ```
/// use scirs2_signal::filter::fir::firwin;
///
/// // Design a 65-tap lowpass filter with Hamming window
/// let h = firwin(65, 0.3, "hamming", true).expect("Operation failed");
///
/// // Design a highpass filter
/// let h = firwin(65, 0.3, "hamming", false).expect("Operation failed");
/// ```
#[allow(dead_code)]
pub fn firwin<T>(
    _numtaps: usize,
    cutoff: T,
    window: &str,
    pass_zero: bool,
) -> SignalResult<Vec<f64>>
where
    T: Float + NumCast + Debug,
{
    if _numtaps < 3 {
        return Err(SignalError::ValueError(
            "Number of taps must be at least 3".to_string(),
        ));
    }

    let wc = validate_cutoff_frequency(cutoff)?;

    if !pass_zero && _numtaps.is_multiple_of(2) {
        return Err(SignalError::ValueError(
            "A highpass filter needs an odd number of taps: with an even number the gain at the Nyquist frequency is zero".to_string(),
        ));
    }

    // Ideal impulse response of the lowpass; the highpass is a unit impulse minus that
    let mid = (_numtaps - 1) as f64 / 2.0;
    let window_coeffs = generate_window(_numtaps, window)?;
    let mut h: Vec<f64> = window_coeffs
        .iter()
        .enumerate()
        .map(|(i, weight)| {
            let n = i as f64 - mid;
            let angle = std::f64::consts::PI * n;
            let lowpass = if n == 0.0 {
                wc
            } else {
                (wc * angle).sin() / angle
            };
            let impulse = if n == 0.0 { 1.0 } else { 0.0 };
            weight
                * if pass_zero {
                    lowpass
                } else {
                    impulse - lowpass
                }
        })
        .collect();

    // Unit gain at DC (lowpass) or at the Nyquist frequency (highpass)
    let gain: f64 = if pass_zero {
        h.iter().sum()
    } else {
        // The middle tap has the sign +1
        h.iter()
            .enumerate()
            .map(|(i, c)| if i % 2 == (_numtaps / 2) % 2 { *c } else { -c })
            .sum()
    };
    if gain != 0.0 {
        h.iter_mut().for_each(|c| *c /= gain);
    }

    Ok(h)
}

/// Parks-McClellan optimal FIR filter design (Remez exchange algorithm)
///
/// Design a linear phase FIR filter using the Parks-McClellan algorithm.
/// The algorithm finds the filter coefficients that minimize the maximum
/// error between the desired and actual frequency response.
///
/// # Arguments
///
/// * `numtaps` - Number of filter taps (filter order + 1)
/// * `bands` - Frequency bands specified as pairs of band edges (0 to 1, where 1 is Nyquist)
/// * `desired` - Desired gain for each band
/// * `weights` - Relative weights for each band. Can be either `num_bands` weights (one per band)
///   or `bands.len()` weights (per-edge, averaged per band).
/// * `max_iter` - Maximum number of iterations (default: 25)
/// * `grid_density` - Grid density for frequency sampling (default: 16)
///
/// # Returns
///
/// * Filter coefficients as a vector
///
/// # Examples
///
/// ```
/// use scirs2_signal::filter::fir::remez;
///
/// // Design a 65-tap lowpass filter
/// // Passband: 0-0.4, Stopband: 0.45-1.0
/// let bands = vec![0.0, 0.4, 0.45, 1.0];
/// let desired = vec![1.0, 1.0, 0.0, 0.0];
/// let h = remez(65, &bands, &desired, None, None, None).expect("Operation failed");
/// ```
#[allow(dead_code)]
pub fn remez(
    numtaps: usize,
    bands: &[f64],
    desired: &[f64],
    weights: Option<&[f64]>,
    max_iter: Option<usize>,
    grid_density: Option<usize>,
) -> SignalResult<Vec<f64>> {
    // Validate inputs
    if numtaps < 3 {
        return Err(SignalError::ValueError(
            "Number of taps must be at least 3".to_string(),
        ));
    }

    if !bands.len().is_multiple_of(2) || bands.len() < 2 {
        return Err(SignalError::ValueError(
            "Bands must be specified as pairs of edges".to_string(),
        ));
    }

    if desired.len() != bands.len() {
        return Err(SignalError::ValueError(
            "Desired array must have same length as bands".to_string(),
        ));
    }

    // Check that bands are monotonically increasing
    for i in 1..bands.len() {
        if bands[i] <= bands[i - 1] {
            return Err(SignalError::ValueError(
                "Band edges must be monotonically increasing".to_string(),
            ));
        }
    }

    // Check that bands are within [0, 1]
    if bands[0] < 0.0 || bands[bands.len() - 1] > 1.0 {
        return Err(SignalError::ValueError(
            "Band edges must be between 0 and 1".to_string(),
        ));
    }

    let num_bands = bands.len() / 2;

    // Resolve per-band weights
    let band_weights: Vec<f64> = if let Some(w) = weights {
        if w.len() == num_bands {
            // One weight per band
            w.to_vec()
        } else if w.len() == bands.len() {
            // Per-edge weights: average each pair
            (0..num_bands)
                .map(|i| (w[2 * i] + w[2 * i + 1]) / 2.0)
                .collect()
        } else {
            return Err(SignalError::ValueError(format!(
                "Weights must have {} (per band) or {} (per edge) elements, got {}",
                num_bands,
                bands.len(),
                w.len()
            )));
        }
    } else {
        vec![1.0; num_bands]
    };

    let max_iter = max_iter.unwrap_or(25);
    let grid_density = grid_density.unwrap_or(16);

    // The amplitude is a cosine polynomial P with `terms` coefficients for an odd number of taps
    // and cos(omega / 2) P for an even number, which makes it zero at the Nyquist frequency
    let odd = !numtaps.is_multiple_of(2);
    let terms = numtaps.div_ceil(2);
    let factor = |omega: f64| if odd { 1.0 } else { (0.5 * omega).cos() };
    if !odd && bands[bands.len() - 1] == 1.0 && desired[desired.len() - 1] != 0.0 {
        return Err(SignalError::ValueError(
            "A filter with an even number of taps has the gain zero at the Nyquist frequency"
                .to_string(),
        ));
    }

    // Dense grid in each band
    let spacing = 1.0 / (grid_density.max(1) * terms) as f64;
    let mut grid: Vec<GridPoint> = Vec::new();
    for band in 0..num_bands {
        let (start, end) = (bands[2 * band], bands[2 * band + 1]);
        let steps = ((end - start) / spacing).ceil().max(1.0) as usize;
        for i in 0..=steps {
            let fraction = i as f64 / steps as f64;
            let omega = std::f64::consts::PI * (start + (end - start) * fraction);
            let scale = factor(omega);
            if scale < 1e-9 {
                continue;
            }
            let wanted = desired[2 * band] * (1.0 - fraction) + desired[2 * band + 1] * fraction;
            grid.push(GridPoint {
                x: omega.cos(),
                desired: wanted / scale,
                weight: band_weights[band] * scale,
                band,
            });
        }
    }

    // Alternation theorem: the error of the best P has terms + 1 extrema of alternating sign
    let count = terms + 1;
    if grid.len() < count {
        return Err(SignalError::ValueError(
            "Grid too small for the requested filter order".to_string(),
        ));
    }
    // Rounding errors of the error curve
    let rounding = 1e-12
        * grid
            .iter()
            .fold(0.0_f64, |m, p| m.max((p.weight * p.desired).abs()));
    // With evenly spread points a long filter with several bands starts so far from the solution
    // that the exchange breaks down in rounding errors. The extrema of a filter of half the length
    // show how the points divide among the bands, so the lengths are doubled up to the wanted one.
    let mut counts = vec![count];
    let mut smallest = count;
    while smallest > 8 {
        smallest = smallest.div_ceil(2);
        counts.push(smallest);
    }
    let mut extrema = vec![0, grid.len() - 1];
    let mut converged = None;
    for &count in counts.iter().rev() {
        extrema = spread(&extrema, count, grid.len());
        converged = None;
        for _ in 0..max_iter.max(1) {
            let (interpolant, delta) = Interpolant::levelled(&grid, &extrema);
            let errors: Vec<f64> = grid
                .iter()
                .map(|p| p.weight * (p.desired - interpolant.at(p.x)))
                .collect();
            let largest = errors.iter().fold(0.0_f64, |max, e| max.max(e.abs()));
            let level = delta.abs() * (1.0 - 1e-9) - rounding;
            let next = exchange(&grid, &errors, level, count);
            if largest <= delta.abs() * (1.0 + 1e-6) + rounding || next.as_ref() == Some(&extrema) {
                converged = Some(interpolant);
                break;
            }
            match next {
                Some(next) => extrema = next,
                None => break,
            }
        }
    }
    let Some(interpolant) = converged else {
        return Err(SignalError::ComputationError(format!(
            "The Remez exchange did not converge within {max_iter} iterations; try more iterations, a denser grid or wider transition bands"
        )));
    };

    // The taps are the inverse discrete Fourier transform of `numtaps` samples of the amplitude
    let n = numtaps as f64;
    let samples: Vec<f64> = (0..=(numtaps - 1) / 2)
        .map(|k| {
            let omega = 2.0 * std::f64::consts::PI * k as f64 / n;
            factor(omega) * interpolant.at(omega.cos())
        })
        .collect();
    let mid = (n - 1.0) / 2.0;
    let mut h = vec![0.0; numtaps];
    for i in 0..numtaps.div_ceil(2) {
        let sum: f64 = samples[1..]
            .iter()
            .enumerate()
            .map(|(k, sample)| {
                let angle = 2.0 * std::f64::consts::PI * (k + 1) as f64 * (i as f64 - mid) / n;
                sample * angle.cos()
            })
            .sum();
        let tap = (samples[0] + 2.0 * sum) / n;
        h[i] = tap;
        h[numtaps - 1 - i] = tap;
    }

    Ok(h)
}

/// Point of the frequency grid of [`remez`]
struct GridPoint {
    /// Cosine of the angular frequency
    x: f64,
    desired: f64,
    weight: f64,
    band: usize,
}

/// Polynomial in barycentric form
struct Interpolant {
    nodes: Vec<(f64, f64, f64)>,
}

impl Interpolant {
    /// Polynomial whose weighted error at the extrema has the same size and alternating signs,
    /// together with that error
    fn levelled(grid: &[GridPoint], extrema: &[usize]) -> (Self, f64) {
        let points: Vec<&GridPoint> = extrema.iter().map(|&i| &grid[i]).collect();
        // Factors of 2 keep the products near 1 (the nodes lie in an interval of length 2)
        let weights: Vec<f64> = points
            .iter()
            .enumerate()
            .map(|(i, p)| {
                points
                    .iter()
                    .enumerate()
                    .filter(|(j, _)| *j != i)
                    .fold(1.0, |w, (_, q)| w / (2.0 * (p.x - q.x)))
            })
            .collect();
        let sign = |i: usize| if i.is_multiple_of(2) { 1.0 } else { -1.0 };
        let (mut numerator, mut denominator) = (0.0, 0.0);
        for (i, (p, w)) in points.iter().zip(&weights).enumerate() {
            numerator += w * p.desired;
            denominator += sign(i) * w / p.weight;
        }
        let delta = numerator / denominator;
        let nodes = points
            .iter()
            .zip(&weights)
            .enumerate()
            .map(|(i, (p, w))| (p.x, p.desired - sign(i) * delta / p.weight, *w))
            .collect();
        (Self { nodes }, delta)
    }

    fn at(&self, x: f64) -> f64 {
        let (mut numerator, mut denominator) = (0.0, 0.0);
        for (node, value, weight) in &self.nodes {
            if x == *node {
                return *value;
            }
            let term = weight / (x - node);
            numerator += term * value;
            denominator += term;
        }
        numerator / denominator
    }
}

/// `count` different grid indices below `len` that are distributed like the given ones
///
/// `points` are at least two increasing indices, and `count` is at least two and at most `len`.
fn spread(points: &[usize], count: usize, len: usize) -> Vec<usize> {
    let last = points.len() - 1;
    let mut spread: Vec<usize> = (0..count)
        .map(|i| {
            let position = i * last;
            let k = (position / (count - 1)).min(last - 1);
            let part = (position - k * (count - 1)) as f64 / (count - 1) as f64;
            points[k] + ((points[k + 1] - points[k]) as f64 * part).round() as usize
        })
        .collect();
    for i in 1..count {
        spread[i] = spread[i].max(spread[i - 1] + 1);
    }
    for (i, index) in spread.iter_mut().enumerate() {
        *index = (*index).min(len - (count - i));
    }
    spread
}

/// `count` extrema of the error with alternating signs, among them the largest one; `None` if there
/// are not so many
///
/// Extrema below the present `level` are left out: with one of them the next level could be lower,
/// and the exchange could run in a circle.
fn exchange(grid: &[GridPoint], errors: &[f64], level: f64, count: usize) -> Option<Vec<usize>> {
    let mut found: Vec<usize> = Vec::new();
    for i in 0..errors.len() {
        let size = |j: usize| errors[j] * errors[i].signum();
        let before = i > 0 && grid[i - 1].band == grid[i].band && size(i - 1) > size(i);
        let after =
            i + 1 < errors.len() && grid[i + 1].band == grid[i].band && size(i + 1) >= size(i);
        if before || after || errors[i] == 0.0 || errors[i].abs() < level {
            continue;
        }
        match found.last_mut() {
            Some(last) if errors[*last].signum() == errors[i].signum() => {
                if errors[i].abs() > errors[*last].abs() {
                    *last = i;
                }
            }
            _ => found.push(i),
        }
    }
    while found.len() > count {
        let size = |k: usize| errors[found[k]].abs();
        if found.len() == count + 1 {
            // Only an end can go without two neighbours of the same sign
            let smaller = if size(0) < size(count) { 0 } else { count };
            found.remove(smaller);
        } else {
            let weakest = (0..found.len() - 1)
                .min_by(|a, b| {
                    size(*a)
                        .max(size(a + 1))
                        .total_cmp(&size(*b).max(size(b + 1)))
                })
                .unwrap_or(0);
            found.drain(weakest..weakest + 2);
        }
    }
    (found.len() == count).then_some(found)
}

/// Generate a window function
///
/// Creates a window function of the specified type and length.
///
/// # Arguments
///
/// * `length` - Window length
/// * `window_type` - Window type ("hamming", "hann", "blackman", "kaiser", etc.)
///
/// # Returns
///
/// * Window coefficients as a vector
#[allow(dead_code)]
fn generate_window(_length: usize, windowtype: &str) -> SignalResult<Vec<f64>> {
    let mut window = vec![0.0; _length];

    match windowtype.to_lowercase().as_str() {
        "hamming" => {
            for (i, w) in window.iter_mut().enumerate() {
                let n = i as f64;
                let total = _length as f64;
                *w = 0.54 - 0.46 * (2.0 * std::f64::consts::PI * n / (total - 1.0)).cos();
            }
        }
        "hann" | "hanning" => {
            for (i, w) in window.iter_mut().enumerate() {
                let n = i as f64;
                let total = _length as f64;
                *w = 0.5 * (1.0 - (2.0 * std::f64::consts::PI * n / (total - 1.0)).cos());
            }
        }
        "blackman" => {
            for (i, w) in window.iter_mut().enumerate() {
                let n = i as f64;
                let total = _length as f64;
                let arg = 2.0 * std::f64::consts::PI * n / (total - 1.0);
                *w = 0.42 - 0.5 * arg.cos() + 0.08 * (2.0 * arg).cos();
            }
        }
        "rectangular" | "boxcar" => {
            window.fill(1.0);
        }
        _ => {
            return Err(SignalError::ValueError(format!(
                "Unknown window type: {}. Supported types: hamming, hann, blackman, rectangular",
                windowtype
            )));
        }
    }

    Ok(window)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_remez_length() {
        let bands = vec![0.0, 0.3, 0.4, 1.0];
        let desired = vec![1.0, 1.0, 0.0, 0.0];
        let h = remez(65, &bands, &desired, None, None, None).unwrap();
        assert_eq!(h.len(), 65);

        let h2 = remez(101, &bands, &desired, None, None, None).unwrap();
        assert_eq!(h2.len(), 101);
    }

    #[test]
    fn test_remez_symmetric() {
        let bands = vec![0.0, 0.3, 0.4, 1.0];
        let desired = vec![1.0, 1.0, 0.0, 0.0];
        let h = remez(65, &bands, &desired, None, None, None).unwrap();

        let n = h.len();
        for i in 0..n / 2 {
            let diff = (h[i] - h[n - 1 - i]).abs();
            assert!(
                diff < 1e-12,
                "Filter not symmetric at index {}: h[{}]={}, h[{}]={}",
                i,
                i,
                h[i],
                n - 1 - i,
                h[n - 1 - i]
            );
        }
    }

    #[test]
    fn test_remez_lowpass_frequency_response() {
        let bands = vec![0.0, 0.3, 0.4, 1.0];
        let desired = vec![1.0, 1.0, 0.0, 0.0];
        let weights = vec![1.0, 10.0];
        let h = remez(65, &bands, &desired, Some(&weights), Some(40), None).unwrap();

        // Compute frequency response at a few points
        let n = h.len();

        // Passband: f=0.15 (well inside passband)
        let f_pass = 0.15 * std::f64::consts::PI;
        let gain_pass: f64 = h
            .iter()
            .enumerate()
            .map(|(i, &c)| c * (f_pass * i as f64).cos())
            .sum();
        assert!(
            gain_pass.abs() > 0.75,
            "Passband gain too low: {}",
            gain_pass.abs()
        );

        // Stopband: f=0.6 (well inside stopband)
        let f_stop = 0.6 * std::f64::consts::PI;
        let gain_stop: f64 = h
            .iter()
            .enumerate()
            .map(|(i, &c)| c * (f_stop * (i as f64 - (n - 1) as f64 / 2.0)).cos())
            .sum();
        assert!(
            gain_stop.abs() < 0.15,
            "Stopband gain too high: {}",
            gain_stop.abs()
        );
    }

    #[test]
    fn test_remez_bandpass_frequency_response() {
        let bands = vec![0.0, 0.15, 0.2, 0.4, 0.45, 1.0];
        let desired = vec![0.0, 0.0, 1.0, 1.0, 0.0, 0.0];
        let weights = vec![10.0, 1.0, 10.0];
        let h = remez(101, &bands, &desired, Some(&weights), Some(40), None).unwrap();

        let n = h.len();
        let mid = (n - 1) as f64 / 2.0;

        // Passband center: f=0.3 (center of passband)
        let f_pass = 0.3 * std::f64::consts::PI;
        let gain_pass: f64 = h
            .iter()
            .enumerate()
            .map(|(i, &c)| c * (f_pass * (i as f64 - mid)).cos())
            .sum();
        assert!(
            gain_pass.abs() > 0.85,
            "Bandpass passband gain too low: {}",
            gain_pass.abs()
        );

        // Lower stopband: f=0.05
        let f_stop_lo = 0.05 * std::f64::consts::PI;
        let gain_stop_lo: f64 = h
            .iter()
            .enumerate()
            .map(|(i, &c)| c * (f_stop_lo * (i as f64 - mid)).cos())
            .sum();
        assert!(
            gain_stop_lo.abs() < 0.15,
            "Lower stopband gain too high: {}",
            gain_stop_lo.abs()
        );

        // Upper stopband: f=0.7
        let f_stop_hi = 0.7 * std::f64::consts::PI;
        let gain_stop_hi: f64 = h
            .iter()
            .enumerate()
            .map(|(i, &c)| c * (f_stop_hi * (i as f64 - mid)).cos())
            .sum();
        assert!(
            gain_stop_hi.abs() < 0.15,
            "Upper stopband gain too high: {}",
            gain_stop_hi.abs()
        );
    }
}
