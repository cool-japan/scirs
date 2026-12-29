// Adaptive multitaper spectral estimation.

use super::utils::compute_fft;
use super::windows::dpss;
use crate::error::{SignalError, SignalResult};
use scirs2_core::ndarray::{Array2, ArrayView1};
use scirs2_core::numeric::Complex64;
use scirs2_core::numeric::{Float, NumCast};
use scirs2_core::random::{Rng, RngExt};
use std::fmt::Debug;

#[allow(unused_imports)]
// PI is only used in doc examples
/// Compute multitaper spectral density estimate with adaptively weighted spectra.
///
/// This function uses the method of Thomson (1982) to adaptively weight the
/// eigenspectra based on their local bias properties.
///
/// # Arguments
///
/// * `x` - Input signal
/// * `fs` - Sampling frequency (default = 1.0)
/// * `nw` - Time-bandwidth product (typically between 2 and 8)
/// * `k` - Number of tapers (default = 2*nw-1)
/// * `nfft` - FFT length (default = signal length)
/// * `adaptive` - If true, use adaptive weighting (default = true)
/// * `return_onesided` - If true, return one-sided spectrum
///
/// # Returns
///
/// * Tuple of (frequencies, power spectral density)
///
/// # Examples
///
/// ```
/// use scirs2_signal::multitaper::adaptive_psd;
/// use std::f64::consts::PI;
///
/// // Generate a test signal (sinusoid with noise)
/// let n = 1024;
/// let fs = 100.0;
/// let t: Vec<f64> = (0..n).map(|i| i as f64 / fs).collect();
/// use scirs2_core::random::{Rng, RngExt};
/// let mut rng = scirs2_core::random::rng();
/// let signal: Vec<f64> = t.iter()
///     .map(|&ti| (2.0 * PI * 10.0 * ti).sin() + 0.1 * rng.random_range(0.0..1.0))
///     .collect();
///
/// // Compute adaptive multitaper power spectral density
/// let (freqs, psd) = adaptive_psd(
///     &signal,
///     Some(fs),
///     Some(4.0), // nw
///     None,      // k = 2*nw-1 = 7
///     None,      // nfft = signal length
///     Some(true), // adaptive weighting
///     Some(true), // one-sided spectrum
/// ).expect("operation should succeed");
///
/// // Basic verification - function should succeed
/// assert!(freqs.len() > 0);
/// assert!(psd.len() > 0);
/// ```
#[allow(clippy::too_many_arguments)]
#[allow(dead_code)]
pub fn adaptive_psd<T>(
    x: &[T],
    fs: Option<f64>,
    nw: Option<f64>,
    k: Option<usize>,
    nfft: Option<usize>,
    adaptive: Option<bool>,
    return_onesided: Option<bool>,
) -> SignalResult<(Vec<f64>, Vec<f64>)>
where
    T: Float + NumCast + Debug,
{
    // Validate input
    if x.is_empty() {
        return Err(SignalError::ValueError("Input signal is empty".to_string()));
    }

    // Convert input to f64
    let x_f64: Vec<f64> = x
        .iter()
        .map(|&val| {
            NumCast::from(val).ok_or_else(|| {
                SignalError::ValueError(format!("Could not convert {:?} to f64", val))
            })
        })
        .collect::<SignalResult<Vec<f64>>>()?;

    // Default parameters
    let n = x_f64.len();
    let fs_val = fs.unwrap_or(1.0);
    let nw_val = nw.unwrap_or(4.0);
    let k_val = k.unwrap_or(((2.0 * nw_val) as usize).saturating_sub(1));
    let nfft_val = nfft.unwrap_or(n);
    let adaptive_val = adaptive.unwrap_or(true);
    let return_onesided_val = return_onesided.unwrap_or(true);

    // Compute DPSS tapers
    let (tapers, eigenvalues_opt) = dpss(n, nw_val, k_val, true)?;

    // Verify eigenvalues are available
    let eigenvalues = match eigenvalues_opt {
        Some(evals) => evals,
        None => {
            return Err(SignalError::ComputationError(
                "Eigenvalues required but not returned from dpss".to_string(),
            ))
        }
    };

    // Apply tapers to the signal
    let mut tapered_signals = Array2::zeros((k_val, n));
    for i in 0..k_val {
        for j in 0..n {
            tapered_signals[[i, j]] = x_f64[j] * tapers[[i, j]];
        }
    }

    // Compute FFT of tapered signals
    let n_freqs = if return_onesided_val {
        nfft_val / 2 + 1
    } else {
        nfft_val
    };
    let mut spectra = Array2::zeros((k_val, n_freqs));

    for i in 0..k_val {
        // Create complex signal for FFT
        let mut signal_complex = vec![Complex64::new(0.0, 0.0); nfft_val];
        for j in 0..n {
            signal_complex[j] = Complex64::new(tapered_signals[[i, j]], 0.0);
        }

        // Compute FFT
        let spectrum = compute_fft(&signal_complex)?;

        // Store eigenspectra (magnitude squared)
        for j in 0..n_freqs {
            spectra[[i, j]] = spectrum[j].norm_sqr();
        }
    }

    // Create frequency array
    let freqs = if return_onesided_val {
        // One-sided spectrum (positive frequencies only)
        let mut f = Vec::with_capacity(n_freqs);
        for i in 0..n_freqs {
            f.push(i as f64 * fs_val / nfft_val as f64);
        }
        f
    } else {
        // Two-sided spectrum
        let mut f = Vec::with_capacity(nfft_val);
        for i in 0..nfft_val {
            if i <= nfft_val / 2 {
                f.push(i as f64 * fs_val / nfft_val as f64);
            } else {
                f.push((i as f64 - nfft_val as f64) * fs_val / nfft_val as f64);
            }
        }
        f
    };

    let mut psd = vec![0.0; n_freqs];

    if adaptive_val {
        psd = adaptive_average(&spectra, &eigenvalues.to_vec(), variance(&x_f64), 150);
    } else {
        let total = eigenvalues.sum();
        for (value, column) in psd.iter_mut().zip(spectra.columns()) {
            *value = column.dot(&eigenvalues) / total;
        }
    }
    to_density(&mut psd, fs_val, nfft_val, return_onesided_val);

    Ok((freqs, psd))
}

/// Variance of a signal about its mean
pub(crate) fn variance(x: &[f64]) -> f64 {
    let n = x.len() as f64;
    let mean = x.iter().sum::<f64>() / n;
    x.iter().map(|v| (v - mean).powi(2)).sum::<f64>() / n
}

/// Thomson's adaptive average of the eigenspectra (one per row) of tapers with the concentrations
/// `ratios`: the weights are `ratio * S^2 / (ratio * S + (1 - ratio) * variance)^2`, where `S` is the
/// result itself (Percival and Walden, 1993, equations 368a and 370a).
pub(crate) fn adaptive_average(
    spectra: &Array2<f64>,
    ratios: &[f64],
    variance: f64,
    max_iter: usize,
) -> Vec<f64> {
    let first = spectra.nrows().min(2);
    let average = |column: ArrayView1<f64>| {
        let mut s = column.iter().take(first).sum::<f64>() / first as f64;
        for _ in 0..max_iter {
            let (mut sum, mut weights) = (0.0, 0.0);
            for (power, ratio) in column.iter().zip(ratios) {
                let noise = (1.0 - ratio).max(0.0) * variance;
                let gain = ratio * s + noise;
                let weight = if gain > 0.0 {
                    ratio * (s / gain).powi(2)
                } else {
                    *ratio
                };
                sum += weight * power;
                weights += weight;
            }
            if weights <= 0.0 {
                break;
            }
            let next = sum / weights;
            let done = (next - s).abs() <= 1e-12 * next;
            s = next;
            if done {
                break;
            }
        }
        s
    };
    spectra.columns().into_iter().map(average).collect()
}

/// From the squared transform of a signal with a taper of the unit norm to the power per frequency.
/// The one-sided spectrum has the power of both signs everywhere except at zero and at the Nyquist
/// frequency.
pub(crate) fn to_density(psd: &mut [f64], fs: f64, nfft: usize, onesided: bool) {
    for (i, value) in psd.iter_mut().enumerate() {
        let twice = onesided && i > 0 && 2 * i != nfft;
        *value *= if twice { 2.0 } else { 1.0 } / fs;
    }
}
