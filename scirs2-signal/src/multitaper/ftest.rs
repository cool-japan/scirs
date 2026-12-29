// F-test for detecting harmonic line components in multitaper spectra
//
// This module implements the F-test for detecting periodic components in signals
// using the multitaper method. The F-test provides a statistical measure to
// identify spectral lines against a background continuum.

use crate::error::{SignalError, SignalResult};
use scirs2_core::ndarray::{Array1, Array2};
use scirs2_core::numeric::Complex64;
use scirs2_core::validation::{check_positive, checkshape};
use statrs::distribution::{ChiSquared, ContinuousCDF, FisherSnedecor};

/// Statistic `model / rest` and the probability of a larger one
fn tail(distribution: &FisherSnedecor, model: f64, rest: f64) -> (f64, f64) {
    if model <= 0.0 || model.is_nan() {
        return (0.0, 1.0);
    }
    let statistic = model / rest;
    if statistic.is_finite() {
        (statistic, distribution.sf(statistic))
    } else {
        (f64::INFINITY, 0.0)
    }
}

/// Compute F-test for line components in multitaper spectrum
///
/// The F-test provides a statistical test for the presence of line components
/// (sinusoidal signals) in the spectrum when only the powers of the eigenspectra are known. A line
/// appears in the tapers of even index alone, because the sum of each odd (antisymmetric) taper is
/// zero. The statistic is the mean power of the even eigenspectra over that of the odd ones. For
/// Gaussian noise with a flat spectrum in the band of the tapers it has the F-distribution with
/// `2 * ceil(k / 2)` and `2 * floor(k / 2)` degrees of freedom.
///
/// [`multitaper_ftest_complex`] is the test of Thomson. It uses the phases, too, and finds weaker
/// lines.
///
/// # Arguments
///
/// * `eigenspectra` - Array of eigenspectra from multitaper analysis (k x nfreq)
/// * `eigenvalues` - Concentration values of the DPSS tapers (only the number is checked; they must be
///   near 1 for the test to hold)
/// * `p_value` - P-value threshold for significance (default = 0.05)
///
/// # Returns
///
/// * `f_statistic` - F-statistic values for each frequency
/// * `p_values` - P-values for each frequency
/// * `significant` - Boolean array indicating significant line components
///
/// # References
///
/// Thomson, D.J. (1982). Spectrum estimation and harmonic analysis.
/// Proceedings of the IEEE, 70(9), 1055-1096.
#[allow(dead_code)]
pub fn multitaper_ftest(
    eigenspectra: &Array2<f64>,
    eigenvalues: &Array1<f64>,
    p_value: Option<f64>,
) -> SignalResult<(Array1<f64>, Array1<f64>, Array1<bool>)> {
    let (k, n_freq) = eigenspectra.dim();
    checkshape(eigenspectra, &[k, n_freq], "eigenspectra")?;
    checkshape(eigenvalues, &[k], "eigenvalues")?;

    let p_threshold = p_value.unwrap_or(0.05);
    check_positive(p_threshold, "p_value")?;
    if p_threshold >= 1.0 {
        return Err(SignalError::ValueError(
            "p_value must be less than 1.0".to_string(),
        ));
    }

    let mut f_statistic = Array1::zeros(n_freq);
    let mut p_values = Array1::zeros(n_freq);
    let mut significant = Array1::from_elem(n_freq, false);

    if k < 2 {
        return Err(SignalError::ValueError(
            "The F-test needs at least 2 tapers".to_string(),
        ));
    }

    let (even, odd) = (k.div_ceil(2) as f64, (k / 2) as f64);
    let f_dist = FisherSnedecor::new(2.0 * even, 2.0 * odd).map_err(|e| {
        SignalError::ComputationError(format!("Failed to create F-distribution: {}", e))
    })?;

    for j in 0..n_freq {
        let mut powers = [0.0; 2];
        for i in 0..k {
            powers[i % 2] += eigenspectra[[i, j]];
        }
        let (f_stat, p) = tail(&f_dist, powers[0] / even, powers[1] / odd);
        f_statistic[j] = f_stat;
        p_values[j] = p;
        significant[j] = p < p_threshold;
    }

    Ok((f_statistic, p_values, significant))
}

/// Refined F-test using regression approach
///
/// This is the test of Thomson (1982). At the frequency of a line with the complex amplitude `a`,
/// the eigenspectrum with taper `k` is `a U_k` plus noise, where `U_k` is the sum of the taper. The
/// statistic compares the power of the fitted line with that of the rest and has the F-distribution
/// with 2 and `2 k - 2` degrees of freedom if there is no line.
///
/// # Arguments
///
/// * `eigenspectra` - Complex eigenspectra before taking magnitude squared
/// * `tapers` - DPSS tapers used in the analysis
/// * `eigenvalues` - Concentration values (one for each taper; they have no other effect)
/// * `p_value` - Significance threshold
///
/// # Returns
///
/// * `f_statistic` - F-statistic values
/// * `line_amplitudes` - Estimated complex amplitudes of line components; `c * cos(...)` has the
///   amplitude `c / 2` at its positive frequency
/// * `significant` - Boolean significance indicators
#[allow(dead_code)]
pub fn multitaper_ftest_complex(
    eigenspectra: &Array2<Complex64>,
    tapers: &Array2<f64>,
    eigenvalues: &Array1<f64>,
    p_value: Option<f64>,
) -> SignalResult<(Array1<f64>, Array1<Complex64>, Array1<bool>)> {
    let (k, n_freq) = eigenspectra.dim();
    let (k_taper, n_time) = tapers.dim();

    if k != k_taper {
        return Err(SignalError::ShapeMismatch(
            "Number of eigenspectra must match number of tapers".to_string(),
        ));
    }

    let p_threshold = p_value.unwrap_or(0.05);

    let mut f_statistic = Array1::zeros(n_freq);
    let mut line_amplitudes = Array1::zeros(n_freq);
    let mut significant = Array1::from_elem(n_freq, false);

    if k < 2 || eigenvalues.len() != k {
        return Err(SignalError::ShapeMismatch(
            "The F-test needs at least 2 tapers and one eigenvalue for each".to_string(),
        ));
    }

    // F-distribution for hypothesis testing
    let (dof1, dof2) = (2.0, 2.0 * (k as f64 - 1.0));
    let f_dist = FisherSnedecor::new(dof1, dof2).map_err(|e| {
        SignalError::ComputationError(format!("Failed to create F-distribution: {}", e))
    })?;

    // Transforms of the tapers at frequency 0
    let sums: Vec<f64> = tapers.outer_iter().map(|taper| taper.sum()).collect();
    let square: f64 = sums.iter().map(|u| u * u).sum();

    for j in 0..n_freq {
        // Least squares for Y_k = a U_k + noise
        let mut amplitude = Complex64::new(0.0, 0.0);
        for (y, u) in eigenspectra.column(j).iter().zip(&sums) {
            amplitude += y * *u;
        }
        amplitude /= square;
        line_amplitudes[j] = amplitude;

        let residuals = eigenspectra.column(j).into_iter().zip(&sums);
        let rest: f64 = residuals
            .map(|(y, u)| (y - amplitude * *u).norm_sqr())
            .sum();
        let (f_stat, p) = tail(&f_dist, amplitude.norm_sqr() * square / dof1, rest / dof2);
        f_statistic[j] = f_stat;
        significant[j] = p < p_threshold;
    }

    Ok((f_statistic, line_amplitudes, significant))
}

/// Harmonic F-test for detecting multiple harmonics
///
/// Tests for the presence of harmonic series (fundamental + overtones)
/// in the multitaper spectrum.
///
/// # Arguments
///
/// * `eigenspectra` - Eigenspectra from multitaper analysis
/// * `eigenvalues` - Taper concentration values
/// * `frequencies` - Frequency array
/// * `fundamental_range` - Range to search for fundamental frequency
/// * `n_harmonics` - Number of harmonics to test
/// * `p_value` - Significance threshold
///
/// # Returns
///
/// * `fundamental_freq` - Detected fundamental frequency (if any)
/// * `harmonic_amplitudes` - F-statistics of [`multitaper_ftest`] at the harmonics (0 above the
///   highest frequency)
/// * `combined_significance` - Probability of such small p-values without a harmonic series (Fisher's
///   method); it does not account for the number of fundamental frequencies that were tried
#[allow(dead_code)]
pub fn harmonic_ftest(
    eigenspectra: &Array2<f64>,
    eigenvalues: &Array1<f64>,
    frequencies: &[f64],
    fundamental_range: (f64, f64),
    n_harmonics: usize,
    p_value: Option<f64>,
) -> SignalResult<(Option<f64>, Vec<f64>, f64)> {
    let (k, n_freq) = eigenspectra.dim();

    if frequencies.len() != n_freq {
        return Err(SignalError::ShapeMismatch(
            "Frequency array length must match eigenspectra".to_string(),
        ));
    }

    let p_threshold = p_value.unwrap_or(0.05);
    check_positive(n_harmonics as f64, "n_harmonics")?;

    if n_freq < 2 {
        return Ok((None, vec![], 1.0));
    }

    // Search for fundamental frequency with strongest harmonic series
    let mut best_fundamental = None;
    let mut best_amplitudes = vec![0.0; n_harmonics];
    let mut best_significance = 1.0;

    // Compute F-statistics for all frequencies
    let (f_stats, p_values, _significant) =
        multitaper_ftest(eigenspectra, eigenvalues, Some(p_threshold))?;

    let (lowest, highest) = fundamental_range;
    for &fundamental in frequencies {
        // Every harmonic of 0 is 0
        if fundamental <= 0.0 || fundamental < lowest || fundamental > highest {
            continue;
        }
        let mut harmonic_amps = vec![0.0; n_harmonics];
        let mut fisher = 0.0;
        let mut valid_harmonics = 0;

        // Test each harmonic
        for h in 0..n_harmonics {
            let harmonic_freq = fundamental * (h + 1) as f64;

            // Find closest frequency bin
            let mut closest_idx = 0;
            let mut min_diff = f64::INFINITY;

            for (j, &f) in frequencies.iter().enumerate() {
                let diff = (f - harmonic_freq).abs();
                if diff < min_diff {
                    min_diff = diff;
                    closest_idx = j;
                }
            }

            // Only include if within reasonable tolerance
            if min_diff < 0.5 * (frequencies[1] - frequencies[0]) {
                harmonic_amps[h] = f_stats[closest_idx];
                fisher -= 2.0 * p_values[closest_idx].max(f64::MIN_POSITIVE).ln();
                valid_harmonics += 1;
            }
        }

        if valid_harmonics > 0 {
            // Combined significance using Fisher's method
            // -2 * sum(ln(p_i)) ~ chi-squared with 2 m degrees of freedom for
            // m harmonics
            let chi_squared = ChiSquared::new(2.0 * valid_harmonics as f64).map_err(|e| {
                SignalError::ComputationError(format!("Failed to create chi-squared: {e}"))
            })?;
            let combined_p = chi_squared.sf(fisher);

            if combined_p < best_significance {
                best_fundamental = Some(fundamental);
                best_amplitudes = harmonic_amps;
                best_significance = combined_p;
            }
        }
    }

    Ok((best_fundamental, best_amplitudes, best_significance))
}
