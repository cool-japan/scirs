// Frequency response estimation methods for system identification

use super::types::{FreqResponseMethod, FreqResponseResult, SysIdConfig};
use super::utils::{compute_fft, next_power_of_2};
use crate::error::{SignalError, SignalResult};
use crate::window::get_window;
use scirs2_core::ndarray::Array1;
use scirs2_core::numeric::Complex64;

/// Estimate frequency response function from input-output data
///
/// # Arguments
/// * `input` - Input signal
/// * `output` - Output signal
/// * `fs` - Sampling frequency
/// * `method` - Frequency response estimation method
/// * `config` - Configuration parameters
///
/// # Returns
/// * Frequency response estimation result
#[allow(dead_code)]
pub fn estimate_frequency_response(
    input: &Array1<f64>,
    output: &Array1<f64>,
    fs: f64,
    method: FreqResponseMethod,
    config: &SysIdConfig,
) -> SignalResult<FreqResponseResult> {
    if input.len() != output.len() {
        return Err(SignalError::ValueError(
            "Input and output signals must have the same length".to_string(),
        ));
    }

    match method {
        FreqResponseMethod::Welch => estimate_freq_response_h1(input, output, fs, config),
        FreqResponseMethod::Periodogram => {
            estimate_freq_response_periodogram(input, output, fs, config)
        }
        FreqResponseMethod::H1 => estimate_freq_response_h1(input, output, fs, config),
        FreqResponseMethod::H2 => estimate_freq_response_h2(input, output, fs, config),
        FreqResponseMethod::CoherenceWeighted => {
            estimate_freq_response_coherence_weighted(input, output, fs, config)
        }
    }
}

/// Averaged auto and cross spectra of the same segments, up to a common factor
struct Spectra {
    frequencies: Array1<f64>,
    xx: Vec<f64>,
    yy: Vec<f64>,
    /// Mean of `conj(X) Y`
    xy: Vec<Complex64>,
}

impl Spectra {
    fn coherence(&self) -> Array1<f64> {
        let power = self.xx.iter().zip(&self.yy).map(|(x, y)| x * y);
        let pairs = self.xy.iter().zip(power);
        pairs
            .map(|(xy, power)| {
                if power > 0.0 {
                    (xy.norm_sqr() / power).min(1.0)
                } else {
                    0.0
                }
            })
            .collect()
    }
}

/// Welch's method for input and output together; the mean of each segment is removed
fn averaged_spectra(
    input: &Array1<f64>,
    output: &Array1<f64>,
    fs: f64,
    config: &SysIdConfig,
) -> SignalResult<Spectra> {
    let n = input.len();
    let nfft = config.nfft.unwrap_or(next_power_of_2(n / 8)).max(2);
    if !(0.0..1.0).contains(&config.overlap) {
        return Err(SignalError::ValueError(format!(
            "The overlap must be in [0, 1), not {}",
            config.overlap
        )));
    }
    if n < nfft {
        return Err(SignalError::ValueError(format!(
            "{n} samples are less than one segment of {nfft}"
        )));
    }
    let step = nfft - (nfft as f64 * config.overlap) as usize;
    let window = get_window(&config.window, nfft, true)?;
    let bins = nfft / 2 + 1;
    let (mut xx, mut yy) = (vec![0.0; bins], vec![0.0; bins]);
    let mut xy = vec![Complex64::new(0.0, 0.0); bins];
    for start in (0..=n - nfft).step_by(step) {
        let spectrum = |signal: &Array1<f64>| {
            let segment = signal.slice(scirs2_core::ndarray::s![start..start + nfft]);
            let mean = segment.sum() / nfft as f64;
            let values = segment.iter().zip(&window).map(|(x, w)| (x - mean) * w);
            scirs2_fft::fft(&values.collect::<Vec<f64>>(), None)
        };
        let (x, y) = (spectrum(input)?, spectrum(output)?);
        for i in 0..bins {
            xx[i] += x[i].norm_sqr();
            yy[i] += y[i].norm_sqr();
            xy[i] += x[i].conj() * y[i];
        }
    }
    let frequencies = Array1::from_shape_fn(bins, |i| i as f64 * fs / nfft as f64);
    Ok(Spectra {
        frequencies,
        xx,
        yy,
        xy,
    })
}

fn ratio(numerator: Complex64, denominator: Complex64) -> Complex64 {
    if denominator.norm_sqr() > 0.0 {
        numerator / denominator
    } else {
        Complex64::new(0.0, 0.0)
    }
}

/// Simple periodogram-based frequency response estimation
///
/// The frequency response `H(f) = Y(f)/X(f)` is computed from a single
/// full-length FFT of the (zero-padded) data, preserving this method's
/// characteristic higher frequency resolution compared to Welch's method.
/// Coherence, however, is mathematically *always exactly 1.0* for any
/// single realization (`|Pxy|^2/(Pxx*Pyy)` reduces identically to 1 when
/// `Pxy = X*conj(Y)`, `Pxx = |X|^2`, `Pyy = |Y|^2` all come from the same
/// single spectrum) -- a genuinely meaningful coherence estimate requires
/// averaging over multiple, independent sub-realizations. This computes
/// that genuine estimate internally by splitting the data into several
/// non-overlapping segments and averaging their cross/auto-spectra, rather
/// than returning a hardcoded constant.
#[allow(dead_code)]
fn estimate_freq_response_periodogram(
    input: &Array1<f64>,
    output: &Array1<f64>,
    fs: f64,
    _config: &SysIdConfig,
) -> SignalResult<FreqResponseResult> {
    let n = input.len();
    let nfft = next_power_of_2(n);

    // Compute FFTs
    let mut input_padded = Array1::<f64>::zeros(nfft);
    let mut output_padded = Array1::<f64>::zeros(nfft);

    input_padded
        .slice_mut(scirs2_core::ndarray::s![0..n])
        .assign(input);
    output_padded
        .slice_mut(scirs2_core::ndarray::s![0..n])
        .assign(output);

    let input_fft = compute_fft(&input_padded);
    let output_fft = compute_fft(&output_padded);

    // Compute frequency response
    let mut freq_response = Array1::<Complex64>::zeros(nfft / 2 + 1);

    for i in 0..=nfft / 2 {
        let idx = if i == nfft / 2 { nfft / 2 } else { i };
        if input_fft[idx].norm() > 1e-12 {
            freq_response[i] = output_fft[idx] / input_fft[idx];
        }
    }

    let freqs = Array1::linspace(0.0, fs / 2.0, nfft / 2 + 1);
    let coherence = estimate_periodogram_coherence(input, output, nfft / 2 + 1);

    Ok(FreqResponseResult {
        frequency_response: freq_response,
        frequencies: freqs,
        coherence,
        confidence_bounds: None,
    })
}

/// Genuine (segment-averaged) coherence estimate for the single-shot
/// periodogram method: splits the data into non-overlapping segments
/// (using the largest power-of-2 segment length that fits at least 4
/// segments, falling back to as many segments as the data allows), then
/// averages each segment's cross- and auto-spectra before forming
/// `|mean(Pxy)|^2 / (mean(Pxx) * mean(Pyy))`, interpolated onto the
/// requested `n_freqs`-point frequency grid.
fn estimate_periodogram_coherence(
    input: &Array1<f64>,
    output: &Array1<f64>,
    n_freqs: usize,
) -> Array1<f64> {
    let n = input.len();
    let mut coherence = Array1::<f64>::ones(n_freqs);

    // Choose the largest power-of-2 segment length giving at least 4
    // segments; fall back to 2 segments, then to a trivial (single
    // segment, coherence=1 by construction) case for very short data.
    let mut seg_len = next_power_of_2((n / 4).max(4));
    while seg_len > 2 && n / seg_len < 4 {
        seg_len /= 2;
    }
    if seg_len < 4 || n / seg_len < 2 {
        return coherence;
    }

    let n_segments = n / seg_len;
    let half = seg_len / 2 + 1;
    let mut pxy_sum = vec![Complex64::new(0.0, 0.0); half];
    let mut pxx_sum = vec![0.0_f64; half];
    let mut pyy_sum = vec![0.0_f64; half];

    for seg in 0..n_segments {
        let start = seg * seg_len;
        let x_seg = input
            .slice(scirs2_core::ndarray::s![start..start + seg_len])
            .to_owned();
        let y_seg = output
            .slice(scirs2_core::ndarray::s![start..start + seg_len])
            .to_owned();
        let x_fft = compute_fft(&x_seg);
        let y_fft = compute_fft(&y_seg);

        for i in 0..half {
            pxy_sum[i] += x_fft[i].conj() * y_fft[i];
            pxx_sum[i] += x_fft[i].norm_sqr();
            pyy_sum[i] += y_fft[i].norm_sqr();
        }
    }

    let mut coherence_native = vec![0.0_f64; half];
    for i in 0..half {
        let denom = pxx_sum[i] * pyy_sum[i];
        coherence_native[i] = if denom > 1e-24 {
            (pxy_sum[i].norm_sqr() / denom).clamp(0.0, 1.0)
        } else {
            0.0
        };
    }

    // Interpolate the (seg_len/2+1)-point native coherence grid onto the
    // requested n_freqs-point grid (nearest-neighbor, sufficient for this
    // secondary diagnostic quantity).
    for (i, coh) in coherence.iter_mut().enumerate() {
        let native_idx = if n_freqs > 1 {
            ((i * (half - 1)) as f64 / (n_freqs - 1).max(1) as f64).round() as usize
        } else {
            0
        };
        *coh = coherence_native[native_idx.min(half - 1)];
    }

    coherence
}

/// H1 estimator `Pxy / Pxx`, unbiased for noise of the output; the same as Welch's method
fn estimate_freq_response_h1(
    input: &Array1<f64>,
    output: &Array1<f64>,
    fs: f64,
    config: &SysIdConfig,
) -> SignalResult<FreqResponseResult> {
    let spectra = averaged_spectra(input, output, fs, config)?;
    let pairs = spectra.xy.iter().zip(&spectra.xx);
    Ok(FreqResponseResult {
        frequency_response: pairs.map(|(xy, xx)| ratio(*xy, (*xx).into())).collect(),
        coherence: spectra.coherence(),
        frequencies: spectra.frequencies,
        confidence_bounds: None,
    })
}

/// H2 estimator `Pyy / Pyx`, unbiased for noise of the input
fn estimate_freq_response_h2(
    input: &Array1<f64>,
    output: &Array1<f64>,
    fs: f64,
    config: &SysIdConfig,
) -> SignalResult<FreqResponseResult> {
    let spectra = averaged_spectra(input, output, fs, config)?;
    let pairs = spectra.xy.iter().zip(&spectra.yy);
    Ok(FreqResponseResult {
        frequency_response: pairs
            .map(|(xy, yy)| ratio((*yy).into(), xy.conj()))
            .collect(),
        coherence: spectra.coherence(),
        frequencies: spectra.frequencies,
        confidence_bounds: None,
    })
}

/// Coherence-weighted frequency response estimation
fn estimate_freq_response_coherence_weighted(
    input: &Array1<f64>,
    output: &Array1<f64>,
    fs: f64,
    config: &SysIdConfig,
) -> SignalResult<FreqResponseResult> {
    let h1 = estimate_freq_response_h1(input, output, fs, config)?;
    let h2 = estimate_freq_response_h2(input, output, fs, config)?;
    let frequency_response = (0..h1.coherence.len())
        .map(|i| {
            let gamma = h1.coherence[i];
            h1.frequency_response[i] * gamma + h2.frequency_response[i] * (1.0 - gamma)
        })
        .collect();
    Ok(FreqResponseResult {
        frequency_response,
        ..h1
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn pseudo_random_sequence(n: usize, seed: u64) -> Vec<f64> {
        let mut state = seed;
        (0..n)
            .map(|_| {
                state ^= state << 13;
                state ^= state >> 7;
                state ^= state << 17;
                (state as f64 / u64::MAX as f64) - 0.5
            })
            .collect()
    }

    #[test]
    fn test_periodogram_coherence_is_high_for_linearly_related_signals() {
        let n = 512;
        let input = Array1::from_vec(pseudo_random_sequence(n, 12345));
        // A clean linear system: output is just a scaled, delayed copy.
        let mut output = Array1::<f64>::zeros(n);
        for i in 1..n {
            output[i] = 2.0 * input[i - 1];
        }

        let config = SysIdConfig::default();
        let result = estimate_freq_response_periodogram(&input, &output, 10.0, &config)
            .expect("periodogram estimation should succeed");

        // The fabricated implementation always returned exactly 0.8 for
        // every frequency bin regardless of the actual relationship
        // between input and output.
        let mean_coherence: f64 =
            result.coherence.iter().sum::<f64>() / result.coherence.len() as f64;
        assert!(
            mean_coherence > 0.7,
            "mean coherence for a clean linear system too low: {mean_coherence}"
        );
        // Not every bin should be exactly 0.8 (the old hardcoded value).
        assert!(result.coherence.iter().any(|&c| (c - 0.8).abs() > 0.05));
    }

    #[test]
    fn test_periodogram_coherence_is_low_for_unrelated_signals() {
        let n = 512;
        let input = Array1::from_vec(pseudo_random_sequence(n, 111));
        let output = Array1::from_vec(pseudo_random_sequence(n, 222));

        let config = SysIdConfig::default();
        let result = estimate_freq_response_periodogram(&input, &output, 10.0, &config)
            .expect("periodogram estimation should succeed");

        let mean_coherence: f64 =
            result.coherence.iter().sum::<f64>() / result.coherence.len() as f64;
        // Two independent random sequences should show low coherence on
        // average; the old stub's constant 0.8 could never reflect this.
        assert!(
            mean_coherence < 0.5,
            "mean coherence for unrelated signals unexpectedly high: {mean_coherence}"
        );
    }

    // Averages of scipy.signal.csd and welch (window 'hann', 64 points, 32 common ones, constant detrend)
    #[test]
    fn welch_estimates() {
        let n = 400;
        let x = Array1::from_vec(pseudo_random_sequence(n, 12345));
        let e = pseudo_random_sequence(n, 999);
        let at = |t: usize, k: usize| if t >= k { x[t - k] } else { 0.0 };
        let y = Array1::from_shape_fn(n, |t| x[t] + 0.7 * at(t, 1) - 0.4 * at(t, 2) + 0.3 * e[t]);
        let config = SysIdConfig {
            nfft: Some(64),
            ..SysIdConfig::default()
        };
        let run = |method| estimate_frequency_response(&x, &y, 10.0, method, &config).expect("ok");
        for (method, values) in [
            (
                FreqResponseMethod::Welch,
                [
                    (1.3325256897388134, 0.06732028147905313),
                    (1.4392664384132956, -0.8254415441392715),
                    (-0.004933019241621975, -0.3629964105445948),
                ],
            ),
            (
                FreqResponseMethod::H1,
                [
                    (1.3325256897388134, 0.06732028147905313),
                    (1.4392664384132956, -0.8254415441392715),
                    (-0.004933019241621975, -0.3629964105445948),
                ],
            ),
            (
                FreqResponseMethod::H2,
                [
                    (1.3796457166558176, 0.0697008235577391),
                    (1.4838788225389778, -0.851027435852994),
                    (-0.010042061336497649, -0.7389454695130586),
                ],
            ),
        ] {
            let result = run(method);
            assert_eq!(result.frequencies.len(), 33);
            assert!((result.frequencies[16] - 2.5).abs() < 1e-15);
            for (bin, (re, im)) in [3, 16, 29].into_iter().zip(values) {
                let expected = Complex64::new(re, im);
                let found = result.frequency_response[bin];
                assert!((found - expected).norm() < 1e-12, "{method:?} {found}");
            }
            for (bin, expected) in [3, 16, 29].into_iter().zip([
                0.9658462847757608,
                0.9699352915830763,
                0.49123572106585583,
            ]) {
                assert!((result.coherence[bin] - expected).abs() < 1e-12);
            }
        }
    }
}
