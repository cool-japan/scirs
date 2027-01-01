use crate::error::SignalResult;
use crate::features::batch::extract_features;
use crate::features::options::FeatureOptions;
use scirs2_core::numeric::{Float, NumCast};
use std::collections::HashMap;
use std::fmt::Debug;

#[allow(unused_imports)]
/// Calculate features commonly used for activity recognition
///
/// This is a convenience function that extracts a specific set of features
/// that are commonly used for human activity recognition.
///
/// # Arguments
///
/// * `signal` - Input time series
/// * `fs` - Sampling frequency
///
/// # Returns
///
/// * A HashMap containing the extracted features
#[allow(dead_code)]
pub fn activity_recognition_features<T>(
    _signal: &[T],
    fs: f64,
) -> SignalResult<HashMap<String, f64>>
where
    T: Float + NumCast + Debug,
{
    let options = FeatureOptions {
        sample_rate: Some(fs),
        spectral: true,
        entropy: true,
        zero_crossings: true,
        peaks: true,
        ..Default::default()
    };

    let mut features = extract_features(_signal, &options)?;

    // Calculate additional features specific to activity recognition
    // 1. Signal magnitude area
    if let Some(signal_f64) = _signal
        .iter()
        .map(|&val| NumCast::from(val))
        .collect::<Option<Vec<f64>>>()
    {
        let sma = signal_f64.iter().map(|&x: &f64| x.abs()).sum::<f64>() / signal_f64.len() as f64;
        features.insert("signal_magnitude_area".to_string(), sma);
    }

    // 2. Mean square of the signal's variation in specific frequency bands (e.g., for accelerometer data)
    let (freqs, psd) = crate::periodogram(
        _signal,
        Some(fs),
        Some("hann"),
        None,
        Some("constant"),
        Some("density"),
    )?;
    let step = freqs.get(1).copied().unwrap_or(0.0);
    for (low, high) in [(0.0, 1.0), (1.0, 3.0), (3.0, 5.0), (5.0, 8.0), (8.0, 12.0)] {
        let inside = freqs
            .iter()
            .zip(&psd)
            .filter(|(f, _)| (low..high).contains(*f));
        features.insert(
            format!("band_{low}_{high}Hz_energy"),
            step * inside.map(|(_, p)| p).sum::<f64>(),
        );
    }

    // 3. Autocorrelation features
    if let Some(signal_f64) = _signal
        .iter()
        .map(|&val| NumCast::from(val))
        .collect::<Option<Vec<f64>>>()
    {
        let max_lag = (0.5 * fs).min((signal_f64.len() as f64) / 3.0) as usize;
        let autocorr = calculate_autocorrelation(&signal_f64, max_lag);

        // Peak in autocorrelation
        let (peak_lag, peak_value) = find_first_peak(&autocorr);

        features.insert("autocorr_peak_lag".to_string(), peak_lag as f64);
        features.insert("autocorr_peak_value".to_string(), peak_value);

        // Autocorrelation at specific lags (e.g., 1/4, 1/2, 3/4 of max_lag)
        for d in [0.25, 0.5, 0.75] {
            let lag = (d * max_lag as f64) as usize;
            if lag < autocorr.len() {
                features.insert(format!("autocorr_lag_{:.2}", d), autocorr[lag]);
            }
        }
    }

    Ok(features)
}

/// Calculate autocorrelation up to a given lag
#[allow(dead_code)]
fn calculate_autocorrelation(signal: &[f64], max_lag: usize) -> Vec<f64> {
    let n = signal.len();
    let mean = signal.iter().sum::<f64>() / n as f64;

    // Subtract mean for unbiased correlation
    let signal_centered: Vec<f64> = signal.iter().map(|&x| x - mean).collect();

    // Calculate autocorrelation for lags from 0 to max_lag
    let mut autocorr = Vec::with_capacity(max_lag + 1);

    // Autocorrelation at lag 0 (variance)
    let variance = signal_centered.iter().map(|&x| x * x).sum::<f64>() / n as f64;
    autocorr.push(1.0); // Normalized autocorrelation at lag 0 is always 1

    // Autocorrelation for lags 1 to max_lag
    for lag in 1..=max_lag {
        if lag >= n {
            autocorr.push(0.0);
            continue;
        }

        let mut sum = 0.0;
        for i in 0..n - lag {
            sum += signal_centered[i] * signal_centered[i + lag];
        }

        // Normalize by variance
        let corr = if variance > 0.0 {
            sum / (variance * (n - lag) as f64)
        } else {
            0.0
        };
        autocorr.push(corr);
    }

    autocorr
}

/// Find the first peak in a vector
#[allow(dead_code)]
fn find_first_peak(signal: &[f64]) -> (usize, f64) {
    if signal.len() <= 2 {
        return (0, if signal.is_empty() { 0.0 } else { signal[0] });
    }

    // Skip first point as it's always 1.0 for autocorrelation
    for i in 2..signal.len() - 1 {
        if signal[i] > signal[i - 1] && signal[i] > signal[i + 1] && signal[i] > 0.1 {
            return (i, signal[i]);
        }
    }

    (0, signal[0])
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Reference: SciPy (`skew`, `kurtosis`, `periodogram`) and the definitions with NumPy
    #[test]
    fn reference_values() {
        let noise = crate::prediction_error::tests::noise(200, 12);
        let signal: Vec<f64> = noise
            .iter()
            .enumerate()
            .map(|(i, x)| x + (0.3 * i as f64).sin())
            .collect();
        let features = activity_recognition_features(&signal, 25.0).expect("features");
        for (name, expected) in [
            ("skewness", -0.16500383669992202),
            ("kurtosis", -1.1405496356217955),
            ("sample_entropy", 1.5251775688163605),
            ("spectral_centroid", 1.7742022249905534),
            ("spectral_spread", 2.131426442522685),
            ("spectral_skewness", 3.605041569673274),
            ("spectral_kurtosis", 12.068122269866011),
            ("spectral_rolloff", 1.25),
            ("spectral_slope", -0.015572999116474655),
            ("spectral_decrease", 0.08852337863532467),
            ("dominant_frequency", 1.25),
            ("dominant_frequency_magnitude", 2.01023627611641),
            ("band_0_1Hz_energy", 0.014136850575852324),
            ("band_1_3Hz_energy", 0.5231355656379962),
            ("band_3_5Hz_energy", 0.00500028490630806),
            ("band_5_8Hz_energy", 0.013077086220024124),
            ("band_8_12Hz_energy", 0.024715438338911294),
        ] {
            let found = features[name];
            let limit = 1e-9 * expected.abs().max(1e-3);
            assert!(
                (found - expected).abs() < limit,
                "{name} {found} {expected}"
            );
        }
        let long = crate::features::entropy::calculate_permutation_entropy(&signal, 12);
        assert!(long > 0.0 && long < 1.0);
    }
}
