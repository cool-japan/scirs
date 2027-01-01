//! High-resolution spectral estimation using eigenvalue methods
//!
//! This module implements MUSIC, ESPRIT, and other eigenvalue-based methods
//! for high-resolution spectral estimation beyond traditional AR/MA methods.

use super::types::*;
use crate::error::{SignalError, SignalResult};
use crate::parametric_advanced::compute_eigendecomposition;
use crate::prediction_error::least_squares;
use scirs2_core::ndarray::{Array1, Array2};
use scirs2_core::numeric::Complex64;
use scirs2_linalg::eig as linalg_eig;
use scirs2_linalg::solve_multiple as linalg_solve_multiple;
use std::f64::consts::PI;

/// High-resolution spectral estimation using eigenvalue methods
///
/// The signal is a sum of sinusoids and white noise; its mean is removed. Each sinusoid takes two dimensions of the signal
/// subspace, whose size is the number of eigenvalues above `svd_threshold` times their mean or, if all of them are
/// above, the minimum of the description length (Wax and Kailath, IEEE Trans. ASSP 33, 387, 1985).
///
/// * `MUSIC`: minima of the projection of the steering vector on the noise subspace
/// * `EigenFilter`: the same with the weights `1 / eigenvalue` (Johnson and DeGraaf, IEEE Trans. ASSP 30, 638, 1982)
/// * `MinNorm`: the shortest vector of the noise subspace with the first element 1 (Kumaresan and Tufts, IEEE Trans.
///   AES 19, 134, 1983)
/// * `ESPRIT`: rotation of the signal subspace
/// * `Pisarenko`: roots of the last eigenvector of the covariance matrix with one dimension of noise
///
/// `power_spectrum` is the pseudospectrum of the method, for `ESPRIT` the one of `MUSIC`: it shows places, not powers.
/// The amplitudes `a` belong to `Re(a exp(2 pi i f t))`, fitted to the signal with least squares, and the
/// phases are their arguments.
pub fn high_resolution_spectral_estimation(
    signal: &[f64],
    config: &HighResolutionConfig,
) -> SignalResult<HighResolutionResult> {
    // Signal validation - check for finite values
    if signal.iter().any(|&x| !x.is_finite()) {
        return Err(SignalError::ValueError(
            "Signal contains non-finite values".to_string(),
        ));
    }

    if config.order < 3 || config.frequency_bins < 2 {
        return Err(SignalError::ValueError(
            "The order must be at least 3 and the number of bins at least 2".to_string(),
        ));
    }
    let n = signal.len();
    if n < config.order * 2 {
        return Err(SignalError::ValueError(
            "Signal too short for high-resolution spectral estimation".to_string(),
        ));
    }

    // Create data matrix for subspace methods
    let data_matrix = create_hankel_matrix(signal, config.order)?;

    // Compute sample covariance matrix
    let mut covariance_matrix = compute_sample_covariance(&data_matrix)?;
    if config.forward_backward {
        let last = config.order - 1;
        let forward = covariance_matrix.clone();
        covariance_matrix = Array2::from_shape_fn(forward.dim(), |(i, j)| {
            0.5 * (forward[(i, j)] + forward[(last - i, last - j)])
        });
    }

    // Eigenvalue decomposition
    let (eigenvalues, eigenvectors) = compute_eigendecomposition(&covariance_matrix)?;
    let eigen_result = EigenResult {
        eigenvalues: eigenvalues.clone(),
        eigenvectors,
    };

    // Estimate number of signals using information criteria
    let estimated_num_signals =
        estimate_number_of_signals(&eigenvalues, data_matrix.nrows(), config)?;

    let spectral_results = match config.method {
        HighResolutionMethod::ESPRIT => {
            esprit_frequency_estimation(signal, &eigen_result, estimated_num_signals, config)?
        }
        HighResolutionMethod::Pisarenko => {
            pisarenko_method(signal, &covariance_matrix, estimated_num_signals, config)?
        }
        _ => subspace_spectrum(signal, &eigen_result, estimated_num_signals, config)?,
    };

    Ok(HighResolutionResult {
        frequency_estimates: spectral_results.frequency_estimates,
        amplitude_estimates: spectral_results.amplitude_estimates,
        phase_estimates: spectral_results.phase_estimates,
        power_spectrum: spectral_results.power_spectrum,
        frequencies: spectral_results.frequencies,
        noise_subspace_dim: config.order - estimated_num_signals,
        signal_subspace_dim: estimated_num_signals,
        eigenvalues,
    })
}

/// Eigenvalue decomposition result
#[derive(Debug, Clone)]
pub struct EigenResult {
    pub eigenvalues: Array1<f64>,
    pub eigenvectors: Array2<f64>,
}

/// High-resolution spectral estimation results
#[derive(Debug, Clone)]
pub struct SpectralResults {
    pub frequency_estimates: Array1<f64>,
    pub amplitude_estimates: Array1<Complex64>,
    pub phase_estimates: Array1<f64>,
    pub power_spectrum: Array1<f64>,
    pub frequencies: Array1<f64>,
}

/// Create Hankel matrix from signal for subspace methods
fn create_hankel_matrix(signal: &[f64], subspace_dimension: usize) -> SignalResult<Array2<f64>> {
    let n = signal.len();
    if subspace_dimension >= n {
        return Err(SignalError::ValueError(
            "Subspace dimension must be smaller than signal length".to_string(),
        ));
    }

    let num_rows = n - subspace_dimension + 1;
    let mut matrix = Array2::zeros((num_rows, subspace_dimension));

    for i in 0..num_rows {
        for j in 0..subspace_dimension {
            matrix[(i, j)] = signal[i + j];
        }
    }

    Ok(matrix)
}

/// Compute sample covariance matrix
fn compute_sample_covariance(data_matrix: &Array2<f64>) -> SignalResult<Array2<f64>> {
    let (m, n) = data_matrix.dim();
    let mut covariance = Array2::zeros((n, n));

    // Compute mean for each column
    let mut means = Array1::zeros(n);
    for j in 0..n {
        means[j] = data_matrix.column(j).sum() / m as f64;
    }

    // Compute covariance matrix
    for i in 0..n {
        for j in 0..n {
            let mut sum = 0.0;
            for k in 0..m {
                sum += (data_matrix[(k, i)] - means[i]) * (data_matrix[(k, j)] - means[j]);
            }
            covariance[(i, j)] = sum / (m - 1) as f64;
        }
    }

    Ok(covariance)
}

/// Estimate the dimension of the signal subspace
fn estimate_number_of_signals(
    eigenvalues: &Array1<f64>,
    snapshots: usize,
    config: &HighResolutionConfig,
) -> SignalResult<usize> {
    let n = eigenvalues.len();
    let mut sorted = eigenvalues.to_vec();
    sorted.sort_by(|a, b| b.total_cmp(a));
    let threshold = sorted.iter().sum::<f64>() / n as f64 * config.svd_threshold;
    let rank = sorted.iter().take_while(|x| **x > threshold).count();
    if rank < n {
        return Ok(rank.max(1));
    }
    let samples = snapshots as f64;
    let length = |k: usize| {
        let noise = &sorted[k..];
        let count = noise.len() as f64;
        let mean = noise.iter().sum::<f64>() / count;
        let log_mean = noise.iter().map(|x| x.ln()).sum::<f64>() / count;
        samples * count * (mean.ln() - log_mean) + 0.5 * (k * (2 * n - k)) as f64 * samples.ln()
    };
    let best = (1..n).min_by(|a, b| length(*a).total_cmp(&length(*b)));
    Ok(best.unwrap_or(1))
}

/// Column numbers in the order of falling eigenvalues
fn falling(eigenvalues: &Array1<f64>) -> Vec<usize> {
    let mut order: Vec<usize> = (0..eigenvalues.len()).collect();
    order.sort_by(|&i, &j| eigenvalues[j].total_cmp(&eigenvalues[i]));
    order
}

/// Vectors whose products with the steering vector vanish at the frequencies of the signal
fn noise_vectors(
    eigen_result: &EigenResult,
    num_signals: usize,
    method: &HighResolutionMethod,
) -> SignalResult<Vec<Array1<f64>>> {
    let order = falling(&eigen_result.eigenvalues);
    let noise = order[num_signals..].iter().map(|&k| {
        let vector = eigen_result.eigenvectors.column(k).to_owned();
        (eigen_result.eigenvalues[k], vector)
    });
    Ok(match method {
        HighResolutionMethod::MinNorm => {
            let mut shortest = Array1::zeros(eigen_result.eigenvalues.len());
            for (_, vector) in noise {
                let first = vector[0];
                shortest.scaled_add(first, &vector);
            }
            // The first element of the projected unit vector is the square of its length
            if !(shortest[0] > 1e-14) {
                return Err(SignalError::ComputationError(
                    "The noise subspace has no vector with the first element 1".to_string(),
                ));
            }
            let first = shortest[0];
            vec![shortest / first]
        }
        HighResolutionMethod::EigenFilter => {
            // Eigenvalues that are 0 up to rounding have the same weight
            let largest = eigen_result.eigenvalues[order[0]];
            noise
                .map(|(value, vector)| vector / value.max(1e-14 * largest).sqrt())
                .collect()
        }
        _ => noise.map(|(_, vector)| vector).collect(),
    })
}

/// Square of the length of the steering vector's projection on `vectors`
fn projection(vectors: &[Array1<f64>], frequency: f64) -> f64 {
    let steering = create_steering_vector(frequency, vectors.first().map_or(0, |v| v.len()));
    let product = |v: &Array1<f64>| {
        v.iter()
            .zip(&steering)
            .map(|(v, s)| s * v)
            .sum::<Complex64>()
    };
    vectors.iter().map(|v| product(v).norm_sqr()).sum()
}

fn pseudospectrum(vectors: &[Array1<f64>], frequencies: &[f64]) -> Array1<f64> {
    let length = vectors.first().map_or(0, |v| v.len()) as f64;
    frequencies
        .iter()
        .map(|&f| length / projection(vectors, f).max(f64::MIN_POSITIVE))
        .collect()
}

/// MUSIC and the methods with other vectors or weights of the noise subspace
fn subspace_spectrum(
    signal: &[f64],
    eigen_result: &EigenResult,
    num_signals: usize,
    config: &HighResolutionConfig,
) -> SignalResult<SpectralResults> {
    let vectors = noise_vectors(eigen_result, num_signals, &config.method)?;
    let frequencies = generate_frequency_grid(config.frequency_bins, config.frequency_range);
    let power_spectrum = pseudospectrum(&vectors, &frequencies);
    let estimates = find_spectral_peaks(
        &power_spectrum,
        &frequencies,
        num_signals.div_ceil(2),
        &|f| projection(&vectors, f),
    );
    with_amplitudes(signal, estimates, power_spectrum, frequencies)
}

/// ESPRIT frequency estimation
fn esprit_frequency_estimation(
    signal: &[f64],
    eigen_result: &EigenResult,
    num_signals: usize,
    config: &HighResolutionConfig,
) -> SignalResult<SpectralResults> {
    let n = eigen_result.eigenvalues.len();
    let order = falling(&eigen_result.eigenvalues);

    // Create signal subspace matrices S1 and S2
    let mut s1 = Array2::zeros((n - 1, num_signals));
    let mut s2 = Array2::zeros((n - 1, num_signals));
    for (col, &idx) in order[..num_signals].iter().enumerate() {
        for row in 0..n - 1 {
            s1[(row, col)] = eigen_result.eigenvectors[(row, idx)];
            s2[(row, col)] = eigen_result.eigenvectors[(row + 1, idx)];
        }
    }
    let estimates = estimate_frequencies_from_subspace(&s1, &s2, num_signals)?;

    let frequencies = generate_frequency_grid(config.frequency_bins, config.frequency_range);
    let vectors = noise_vectors(eigen_result, num_signals, &HighResolutionMethod::MUSIC)?;
    let power_spectrum = pseudospectrum(&vectors, &frequencies);
    with_amplitudes(signal, estimates, power_spectrum, frequencies)
}

/// Pisarenko harmonic decomposition method
fn pisarenko_method(
    signal: &[f64],
    covariance: &Array2<f64>,
    num_signals: usize,
    config: &HighResolutionConfig,
) -> SignalResult<SpectralResults> {
    // In a matrix with more dimensions of noise the last eigenvector would have roots without meaning
    let size = num_signals + 1;
    let part = Array2::from_shape_fn((size, size), |(i, j)| covariance[(i, j)]);
    let (eigenvalues, eigenvectors) = compute_eigendecomposition(&part)?;
    let last = falling(&eigenvalues)[num_signals];
    let vector = eigenvectors.column(last).to_owned();
    let mut estimates = find_polynomial_roots(&vector)?;
    estimates.truncate(num_signals.div_ceil(2));
    estimates.sort_by(|a, b| a.total_cmp(b));

    let frequencies = generate_frequency_grid(config.frequency_bins, config.frequency_range);
    let power_spectrum = pseudospectrum(&[vector], &frequencies);
    with_amplitudes(signal, estimates, power_spectrum, frequencies)
}

/// Add the amplitudes of the sinusoids, which are fitted to the signal together with a constant
fn with_amplitudes(
    signal: &[f64],
    mut estimates: Vec<f64>,
    power_spectrum: Array1<f64>,
    frequencies: Vec<f64>,
) -> SignalResult<SpectralResults> {
    let n = signal.len();
    // Lines closer than this can not be told apart, and one at 0 is the constant
    let resolution = 1e-3 / n as f64;
    estimates.retain(|f| *f > resolution);
    estimates.dedup_by(|a, b| (*a - *b).abs() < resolution);
    let mut columns = vec![vec![1.0; n]];
    for f in &estimates {
        let wave = |part: fn(f64) -> f64| (0..n).map(|t| part(2.0 * PI * f * t as f64)).collect();
        columns.push(wave(f64::cos));
        if 0.5 - f > resolution {
            columns.push(wave(f64::sin));
        }
    }
    let (fit, _) = least_squares(&columns, signal);
    let mut parts = fit.iter().skip(1);
    let amplitudes: Vec<Complex64> = estimates
        .iter()
        .map(|f| {
            let cosine = parts.next().copied().unwrap_or(f64::NAN);
            let sine = if 0.5 - f > resolution {
                parts.next().copied().unwrap_or(f64::NAN)
            } else {
                0.0
            };
            Complex64::new(cosine, -sine)
        })
        .collect();
    Ok(SpectralResults {
        frequency_estimates: Array1::from_vec(estimates),
        phase_estimates: amplitudes.iter().map(|a| a.arg()).collect(),
        amplitude_estimates: Array1::from_vec(amplitudes),
        power_spectrum,
        frequencies: Array1::from_vec(frequencies),
    })
}

/// Generate frequency grid
fn generate_frequency_grid(num_points: usize, frequency_range: (f64, f64)) -> Vec<f64> {
    let (f_min, f_max) = frequency_range;
    let delta_f = (f_max - f_min) / (num_points - 1) as f64;

    (0..num_points)
        .map(|i| f_min + i as f64 * delta_f)
        .collect()
}

/// Create steering vector for given frequency
fn create_steering_vector(frequency: f64, length: usize) -> Array1<Complex64> {
    let mut vector = Array1::zeros(length);
    for k in 0..length {
        let phase = -2.0 * PI * frequency * k as f64;
        vector[k] = Complex64::new(phase.cos(), phase.sin());
    }
    vector
}

/// The highest local maxima of the spectrum, moved to the minima of `inverse` between the neighbours on the grid
fn find_spectral_peaks(
    spectrum: &Array1<f64>,
    frequencies: &[f64],
    num_peaks: usize,
    inverse: &dyn Fn(f64) -> f64,
) -> Vec<f64> {
    let last = spectrum.len() - 1;
    let mut peaks: Vec<(f64, f64)> = (0..=last)
        .filter(|&i| {
            (i == 0 || spectrum[i] > spectrum[i - 1])
                && (i == last || spectrum[i] >= spectrum[i + 1])
        })
        .map(|i| {
            let (mut low, mut high) = (
                frequencies[i.saturating_sub(1)],
                frequencies[(i + 1).min(last)],
            );
            // Golden section search
            let ratio = 0.5 * (5.0_f64.sqrt() - 1.0);
            for _ in 0..60 {
                let width = ratio * (high - low);
                if inverse(high - width) < inverse(low + width) {
                    high = low + width;
                } else {
                    low = high - width;
                }
            }
            let place = 0.5 * (low + high);
            (place, inverse(place))
        })
        .collect();
    peaks.sort_by(|a, b| a.1.total_cmp(&b.1));
    peaks.truncate(num_peaks);
    let mut places: Vec<f64> = peaks.into_iter().map(|(place, _)| place).collect();
    places.sort_by(|a, b| a.total_cmp(b));
    places
}

/// Estimate frequencies from signal subspace matrices (ESPRIT rotational
/// invariance technique).
///
/// Solves the shift-invariance equation `S1 * Phi = S2` for `Phi` in the
/// least-squares sense, then recovers the frequencies from the phase of
/// `Phi`'s (generally complex) eigenvalues, which lie on/near the unit
/// circle at `exp(j*2*pi*f_k)` for a genuine rotational-invariance
/// structure. This replaces a previous stand-in that ignored `s1`/`s2`
/// entirely and returned hardcoded evenly-spaced frequencies.
fn estimate_frequencies_from_subspace(
    s1: &Array2<f64>,
    s2: &Array2<f64>,
    num_signals: usize,
) -> SignalResult<Vec<f64>> {
    if num_signals == 0 || s1.nrows() == 0 {
        return Ok(Vec::new());
    }

    // Solve S1 * Phi = S2 via the real normal equations
    // (S1^T S1) Phi = S1^T S2 (Phi is num_signals x num_signals).
    let s1t = s1.t();
    let ata = s1t.dot(s1);
    let atb = s1t.dot(s2);

    let phi = linalg_solve_multiple(&ata.view(), &atb.view(), None).map_err(|e| {
        SignalError::ComputationError(format!("ESPRIT rotation-operator solve failed: {e}"))
    })?;

    // Phi is generally not symmetric: its eigenvalues are genuinely complex
    // in general, and it is exactly their phase that encodes the
    // frequency estimates, so a general (complex) eigendecomposition is
    // required here.
    let (eigenvalues, _) = linalg_eig(&phi.view(), None).map_err(|e| {
        SignalError::ComputationError(format!("ESPRIT eigenvalue computation failed: {e}"))
    })?;

    // Real coefficients guarantee eigenvalues occur in complex-conjugate
    // pairs; keep one (non-negative angle) representative of each so the
    // same physical tone is not reported twice.
    let mut frequencies: Vec<f64> = eigenvalues
        .iter()
        .filter(|z| z.im >= 0.0)
        .map(|z| z.im.atan2(z.re).abs() / (2.0 * PI))
        .collect();

    frequencies.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
    Ok(frequencies)
}

/// Find polynomial roots via the companion-matrix eigenvalue method
/// (Pisarenko harmonic decomposition).
///
/// `coefficients` are interpreted as the coefficients (from lowest to
/// highest degree) of the characteristic polynomial formed from the
/// noise-subspace eigenvector; in the noiseless case its roots lie exactly
/// on the unit circle at `exp(j*2*pi*f_k)` for each embedded sinusoid.
/// Roots are found as the eigenvalues of the real companion matrix (a
/// numerically robust, standard technique), then ranked by closeness to
/// the unit circle since genuine spectral-line roots stay close to it even
/// under noise. This replaces a previous stand-in that ignored
/// `coefficients` entirely and returned a hardcoded `[0.1, 0.3, 0.5]`.
fn find_polynomial_roots(coefficients: &Array1<f64>) -> SignalResult<Vec<f64>> {
    let p = coefficients.len();
    if p < 2 {
        return Ok(Vec::new());
    }

    // Determine the effective polynomial degree, ignoring negligible
    // leading coefficients (which would otherwise introduce spurious roots
    // at infinity into a companion-matrix formulation).
    let mut degree = p - 1;
    while degree > 0 && coefficients[degree].abs() < 1e-12 {
        degree -= 1;
    }
    if degree == 0 {
        return Ok(Vec::new());
    }

    // Build the companion matrix of the monic polynomial
    // z^degree + a_{degree-1} z^{degree-1} + ... + a_0 = 0, with
    // a_i = coefficients[i] / coefficients[degree].
    let leading = coefficients[degree];
    let mut companion = Array2::<f64>::zeros((degree, degree));
    for i in 1..degree {
        companion[(i, i - 1)] = 1.0;
    }
    for i in 0..degree {
        companion[(i, degree - 1)] = -coefficients[i] / leading;
    }

    let (roots, _) = linalg_eig(&companion.view(), None).map_err(|e| {
        SignalError::ComputationError(format!("Pisarenko polynomial rooting failed: {e}"))
    })?;

    // Keep one representative per complex-conjugate pair (non-negative
    // angle), ranked by closeness to the unit circle (genuine spectral-line
    // roots lie on it; roots further away are numerical/noise artifacts).
    let mut candidates: Vec<(f64, f64)> = roots
        .iter()
        .filter(|z| z.im >= 0.0)
        .map(|z| {
            let frequency = z.im.atan2(z.re).abs() / (2.0 * PI);
            let distance_from_unit_circle = (z.norm() - 1.0).abs();
            (frequency, distance_from_unit_circle)
        })
        .collect();

    candidates.sort_by(|a, b| a.1.partial_cmp(&b.1).unwrap_or(std::cmp::Ordering::Equal));

    Ok(candidates.into_iter().map(|(f, _)| f).collect())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_high_resolution_spectral_estimation() {
        // Use longer signal with more spectral content for high-resolution estimation
        let mut signal = vec![];
        for i in 0..128 {
            signal.push(
                1.0 + 0.8 * (i as f64 * 0.1).sin()
                    + 0.6 * (i as f64 * 0.15).cos()
                    + 0.4 * (i as f64 * 0.05).sin()
                    + 0.1 * scirs2_core::random::random::<f64>(), // Add small amount of noise
            );
        }
        let config = HighResolutionConfig::default();

        let result = high_resolution_spectral_estimation(&signal, &config);
        if result.is_err() {
            println!("High-resolution error: {:?}", result.as_ref().err());
        }
        assert!(result.is_ok());

        let hr_result = result.expect("Operation failed");
        assert!(!hr_result.frequency_estimates.is_empty());
        assert!(!hr_result.eigenvalues.is_empty());
        assert!(hr_result.signal_subspace_dim > 0);
    }

    #[test]
    fn test_create_hankel_matrix() {
        let signal = vec![1.0, 2.0, 3.0, 4.0, 5.0];
        let result = create_hankel_matrix(&signal, 3);
        assert!(result.is_ok());

        let matrix = result.expect("Operation failed");
        assert_eq!(matrix.dim(), (3, 3));
        assert_eq!(matrix[(0, 0)], 1.0);
        assert_eq!(matrix[(0, 2)], 3.0);
        assert_eq!(matrix[(2, 0)], 3.0);
    }

    #[test]
    fn test_compute_sample_covariance() {
        let matrix = Array2::from_shape_vec((3, 2), vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0])
            .expect("Operation failed");
        let result = compute_sample_covariance(&matrix);
        assert!(result.is_ok());

        let covariance = result.expect("Operation failed");
        assert_eq!(covariance.dim(), (2, 2));
        assert!(covariance[(0, 0)] > 0.0); // Variance should be positive
    }

    #[test]
    fn test_estimate_frequencies_from_subspace_tracks_changing_rotation() {
        // A fixed, non-trivial (non-constant) pair of signal-subspace basis
        // vectors; the *only* thing that changes between the two recover()
        // calls below is the true rotation angle encoded via `s2`.
        let s1 = Array2::from_shape_vec(
            (5, 2),
            vec![1.0, 0.3, 0.5, 1.2, 1.4, 0.2, 0.1, 0.9, 0.8, 0.6],
        )
        .expect("Operation failed");

        let recover = |f0: f64| -> f64 {
            let w = 2.0 * PI * f0;
            let phi_true =
                Array2::from_shape_vec((2, 2), vec![w.cos(), -w.sin(), w.sin(), w.cos()])
                    .expect("Operation failed");
            let s2 = s1.dot(&phi_true);
            let frequencies = estimate_frequencies_from_subspace(&s1, &s2, 2)
                .expect("frequency estimation should succeed");
            frequencies
                .iter()
                .map(|&f| (f - f0).abs())
                .fold(f64::INFINITY, f64::min)
        };

        // Two distinct target frequencies, neither equal to the old stub's
        // fixed `0.1 + i*0.1` output ([0.1, 0.2] for num_signals=2), should
        // both be recovered to high precision from the exact (noiseless)
        // rotational-invariance relationship S2 = S1 * Phi.
        assert!(
            recover(0.37) < 1e-6,
            "failed to recover frequency 0.37 from a real rotation"
        );
        assert!(
            recover(0.18) < 1e-6,
            "failed to recover frequency 0.18 from a real rotation"
        );
    }

    #[test]
    fn test_estimate_frequencies_from_subspace_empty_when_no_signals() {
        let s1 = Array2::from_shape_vec((3, 2), vec![1.0, 0.2, 0.4, 0.9, 0.3, 0.7])
            .expect("Operation failed");
        let s2 = s1.clone();
        let frequencies = estimate_frequencies_from_subspace(&s1, &s2, 0)
            .expect("frequency estimation should succeed");
        assert!(frequencies.is_empty());
    }

    #[test]
    fn test_find_polynomial_roots_recovers_known_frequency() {
        let f0 = 0.23_f64;
        let w = 2.0 * PI * f0;
        // Ascending-degree coefficients of z^2 - 2*cos(w)*z + 1, whose
        // roots are exp(+-j*w) exactly on the unit circle.
        let coefficients = Array1::from_vec(vec![1.0, -2.0 * w.cos(), 1.0]);

        let frequencies =
            find_polynomial_roots(&coefficients).expect("polynomial rooting should succeed");

        assert!(!frequencies.is_empty());
        let min_err = frequencies
            .iter()
            .map(|&f| (f - f0).abs())
            .fold(f64::INFINITY, f64::min);
        assert!(
            min_err < 1e-6,
            "expected a frequency near {f0}, got {:?}",
            frequencies
        );
        // Not the old hardcoded stand-in output, which ignored `coefficients`.
        assert_ne!(frequencies, vec![0.1, 0.3, 0.5]);
    }

    #[test]
    fn test_find_polynomial_roots_tracks_changing_frequency() {
        // Same construction as above but at a different target frequency;
        // a stub returning a fixed [0.1, 0.3, 0.5] regardless of input
        // could not satisfy both this and the previous test simultaneously.
        let f0 = 0.41_f64;
        let w = 2.0 * PI * f0;
        let coefficients = Array1::from_vec(vec![1.0, -2.0 * w.cos(), 1.0]);

        let frequencies =
            find_polynomial_roots(&coefficients).expect("polynomial rooting should succeed");
        let min_err = frequencies
            .iter()
            .map(|&f| (f - f0).abs())
            .fold(f64::INFINITY, f64::min);
        assert!(
            min_err < 1e-6,
            "expected a frequency near {f0}, got {:?}",
            frequencies
        );
    }

    const METHODS: [HighResolutionMethod; 5] = [
        HighResolutionMethod::MUSIC,
        HighResolutionMethod::ESPRIT,
        HighResolutionMethod::Pisarenko,
        HighResolutionMethod::EigenFilter,
        HighResolutionMethod::MinNorm,
    ];
    const LINES: [(f64, f64, f64); 3] = [(0.0812, 1.5, 0.4), (0.1, 0.7, -2.0), (0.3333, 1.0, 1.1)];

    fn lines(noise: f64) -> Vec<f64> {
        let wave = |t: f64| -> f64 {
            let parts = LINES
                .iter()
                .map(|(f, a, p)| a * (2.0 * PI * f * t + p).cos());
            3.0 + parts.sum::<f64>()
        };
        let random = crate::prediction_error::tests::noise(256, 5);
        (0..256)
            .map(|t| wave(t as f64) + noise * random[t])
            .collect()
    }

    #[test]
    fn lines_without_noise_are_exact() {
        for method in METHODS {
            let config = HighResolutionConfig {
                method: method.clone(),
                ..Default::default()
            };
            let found = high_resolution_spectral_estimation(&lines(0.0), &config).expect("lines");
            assert_eq!(found.signal_subspace_dim, 6);
            assert_eq!(found.frequency_estimates.len(), 3, "{method:?}");
            for (k, (f, a, p)) in LINES.into_iter().enumerate() {
                let error = (found.frequency_estimates[k] - f).abs();
                assert!(error < 1e-6, "{method:?} {f} {error}");
                let error = (found.amplitude_estimates[k] - Complex64::from_polar(a, p)).norm();
                assert!(error < 1e-3, "{method:?} {f} {error}");
                assert!((found.phase_estimates[k] - p).abs() < 1e-3);
            }
        }
    }

    #[test]
    fn lines_in_noise() {
        for method in METHODS {
            // The method of Pisarenko is not consistent for lines as close as these
            if method == HighResolutionMethod::Pisarenko {
                continue;
            }
            let config = HighResolutionConfig {
                method: method.clone(),
                order: 60,
                ..Default::default()
            };
            let found = high_resolution_spectral_estimation(&lines(0.5), &config).expect("lines");
            for (f, a, _) in LINES {
                let distance = |k: &usize| (found.frequency_estimates[*k] - f).abs();
                let nearest = (0..found.frequency_estimates.len())
                    .min_by(|i, j| distance(i).total_cmp(&distance(j)))
                    .expect("line");
                assert!(
                    distance(&nearest) < 1e-3,
                    "{method:?} {f} {}",
                    distance(&nearest)
                );
                let amplitude = found.amplitude_estimates[nearest].norm();
                assert!((amplitude - a).abs() < 0.1, "{method:?} {f} {amplitude}");
            }
        }
    }
}
