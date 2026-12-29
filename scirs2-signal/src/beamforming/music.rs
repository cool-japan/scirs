//! MUSIC (MUltiple SIgnal Classification) DOA Estimation
//!
//! MUSIC decomposes the covariance matrix eigenspace into signal and noise
//! subspaces and evaluates the pseudo-spectrum:
//!
//! `P_MUSIC(theta) = 1 / (a^H(theta) E_n E_n^H a(theta))`
//!
//! where `E_n` are the noise eigenvectors.
//!
//! This module provides:
//! - [`MUSICEstimator`]: standard MUSIC for DOA estimation
//! - [`RootMUSIC`]: polynomial rooting variant for ULA (no grid search)
//! - [`estimate_num_sources`]: AIC/MDL source number estimation
//!
//! Pure Rust, no unwrap(), snake_case naming.

use crate::beamforming::array::{estimate_covariance, steering_vector_ula};
use crate::error::{SignalError, SignalResult};
use scirs2_core::numeric::Complex64;
use std::f64::consts::PI;

// ---------------------------------------------------------------------------
// Result types
// ---------------------------------------------------------------------------

/// Result of MUSIC DOA estimation
#[derive(Debug, Clone)]
pub struct MUSICDOAResult {
    /// Estimated DOA angles in radians
    pub doa_estimates: Vec<f64>,
    /// MUSIC pseudo-spectrum values at scan points
    pub pseudo_spectrum: Vec<f64>,
    /// Scan grid (angles in radians)
    pub scan_grid: Vec<f64>,
    /// Eigenvalues of the covariance matrix (descending order)
    pub eigenvalues: Vec<f64>,
    /// Number of sources used
    pub n_sources: usize,
}

/// Result of Root-MUSIC
#[derive(Debug, Clone)]
pub struct RootMUSICResult {
    /// Estimated DOA angles in radians
    pub doa_estimates: Vec<f64>,
    /// Corresponding z-plane roots
    pub roots: Vec<Complex64>,
    /// Eigenvalues (descending)
    pub eigenvalues: Vec<f64>,
}

/// Source number estimation result
#[derive(Debug, Clone)]
pub struct SourceNumberEstimate {
    /// AIC estimate
    pub aic: usize,
    /// MDL estimate
    pub mdl: usize,
    /// AIC criterion values for each candidate k
    pub aic_values: Vec<f64>,
    /// MDL criterion values for each candidate k
    pub mdl_values: Vec<f64>,
    /// Eigenvalues used
    pub eigenvalues: Vec<f64>,
}

// ---------------------------------------------------------------------------
// MUSIC Estimator
// ---------------------------------------------------------------------------

/// Configuration for the MUSIC estimator
#[derive(Debug, Clone)]
pub struct MUSICConfig {
    /// Number of sources to detect
    pub n_sources: usize,
    /// Element spacing in wavelengths (default 0.5)
    pub element_spacing: f64,
    /// Number of scan points in the angular grid
    pub n_scan: usize,
    /// Minimum scan angle in radians
    pub angle_min: f64,
    /// Maximum scan angle in radians
    pub angle_max: f64,
}

impl Default for MUSICConfig {
    fn default() -> Self {
        Self {
            n_sources: 1,
            element_spacing: 0.5,
            n_scan: 360,
            angle_min: -PI / 2.0,
            angle_max: PI / 2.0,
        }
    }
}

/// MUSIC DOA estimator
///
/// Given the sample covariance matrix R and the number of sources d,
/// MUSIC decomposes the eigenspace into signal and noise subspaces.
#[derive(Debug, Clone)]
pub struct MUSICEstimator {
    /// Number of array elements
    n_elements: usize,
    /// Configuration
    config: MUSICConfig,
}

impl MUSICEstimator {
    /// Create a new MUSIC estimator
    pub fn new(n_elements: usize, config: MUSICConfig) -> SignalResult<Self> {
        if n_elements < 2 {
            return Err(SignalError::ValueError(
                "MUSIC requires at least 2 array elements".to_string(),
            ));
        }
        if config.n_sources == 0 || config.n_sources >= n_elements {
            return Err(SignalError::ValueError(format!(
                "n_sources ({}) must be in [1, {})",
                config.n_sources, n_elements
            )));
        }
        Ok(Self { n_elements, config })
    }

    /// Estimate DOA from snapshot data
    ///
    /// # Arguments
    ///
    /// * `data` - Snapshot matrix `[n_elements][n_snapshots]`
    pub fn estimate(&self, data: &[Vec<Complex64>]) -> SignalResult<MUSICDOAResult> {
        if data.len() != self.n_elements {
            return Err(SignalError::DimensionMismatch(format!(
                "Data has {} rows, expected {}",
                data.len(),
                self.n_elements
            )));
        }
        let cov_nested = estimate_covariance(data)?;
        self.estimate_from_covariance(&cov_nested)
    }

    /// Estimate DOA from covariance matrix (`Vec<Vec<Complex64>>` format)
    pub fn estimate_from_covariance(
        &self,
        covariance: &[Vec<Complex64>],
    ) -> SignalResult<MUSICDOAResult> {
        let m = self.n_elements;
        if covariance.len() != m {
            return Err(SignalError::DimensionMismatch(format!(
                "Covariance size {} does not match n_elements {}",
                covariance.len(),
                m
            )));
        }

        // Convert to flat format for eigendecomposition
        let mut cov_flat = vec![Complex64::new(0.0, 0.0); m * m];
        for i in 0..m {
            for j in 0..m {
                cov_flat[i * m + j] = covariance[i][j];
            }
        }

        let (eigenvalues, eigenvectors) = crate::eig::hermitian_descending(&cov_flat, m)?;

        // Noise subspace: eigenvectors for smallest eigenvalues (indices n_sources..)
        let noise_evecs = &eigenvectors[self.config.n_sources..];

        // Compute pseudo-spectrum
        let scan_grid = linspace(
            self.config.angle_min,
            self.config.angle_max,
            self.config.n_scan,
        );
        let mut pseudo_spectrum = Vec::with_capacity(scan_grid.len());

        for &theta in &scan_grid {
            let sv = ula_steering_vector_fast(m, theta, self.config.element_spacing);
            let mut proj_sq = 0.0_f64;
            for ev in noise_evecs {
                let mut dot = Complex64::new(0.0, 0.0);
                for k in 0..m {
                    dot += ev[k].conj() * sv[k];
                }
                proj_sq += dot.norm_sqr();
            }
            let ps_val = if proj_sq > 1e-30 { 1.0 / proj_sq } else { 1e30 };
            pseudo_spectrum.push(ps_val);
        }

        // Find peaks
        let doa_estimates = find_peaks(&pseudo_spectrum, &scan_grid, self.config.n_sources);

        Ok(MUSICDOAResult {
            doa_estimates,
            pseudo_spectrum,
            scan_grid,
            eigenvalues,
            n_sources: self.config.n_sources,
        })
    }

    /// Get number of elements
    pub fn n_elements(&self) -> usize {
        self.n_elements
    }

    /// Get configuration
    pub fn config(&self) -> &MUSICConfig {
        &self.config
    }
}

// ---------------------------------------------------------------------------
// Root-MUSIC
// ---------------------------------------------------------------------------

/// Root-MUSIC: polynomial rooting variant for ULA
///
/// Instead of scanning a grid, Root-MUSIC forms a polynomial from the noise
/// subspace projection matrix and finds roots closest to the unit circle.
/// This avoids grid search and provides more precise estimates.
#[derive(Debug, Clone)]
pub struct RootMUSIC {
    /// Number of array elements
    n_elements: usize,
    /// Number of sources
    n_sources: usize,
    /// Element spacing in wavelengths
    element_spacing: f64,
}

impl RootMUSIC {
    /// Create a new Root-MUSIC estimator
    pub fn new(n_elements: usize, n_sources: usize, element_spacing: f64) -> SignalResult<Self> {
        if n_elements < 2 {
            return Err(SignalError::ValueError(
                "Root-MUSIC requires at least 2 elements".to_string(),
            ));
        }
        if n_sources == 0 || n_sources >= n_elements {
            return Err(SignalError::ValueError(format!(
                "n_sources ({}) must be in [1, {})",
                n_sources, n_elements
            )));
        }
        if element_spacing <= 0.0 {
            return Err(SignalError::ValueError(
                "element_spacing must be positive".to_string(),
            ));
        }
        Ok(Self {
            n_elements,
            n_sources,
            element_spacing,
        })
    }

    /// Estimate DOA from snapshot data
    pub fn estimate(&self, data: &[Vec<Complex64>]) -> SignalResult<RootMUSICResult> {
        let cov_nested = estimate_covariance(data)?;
        self.estimate_from_covariance(&cov_nested)
    }

    /// Estimate DOA from covariance matrix
    pub fn estimate_from_covariance(
        &self,
        covariance: &[Vec<Complex64>],
    ) -> SignalResult<RootMUSICResult> {
        let m = self.n_elements;
        if covariance.len() != m {
            return Err(SignalError::DimensionMismatch(format!(
                "Covariance size {} does not match n_elements {}",
                covariance.len(),
                m
            )));
        }

        let mut cov_flat = vec![Complex64::new(0.0, 0.0); m * m];
        for i in 0..m {
            for j in 0..m {
                cov_flat[i * m + j] = covariance[i][j];
            }
        }

        let (eigenvalues, eigenvectors) = crate::eig::hermitian_descending(&cov_flat, m)?;
        let noise_evecs = &eigenvectors[self.n_sources..];

        // Build noise subspace projection matrix C = E_n E_n^H (m x m)
        let mut c_mat = vec![Complex64::new(0.0, 0.0); m * m];
        for ev in noise_evecs {
            for i in 0..m {
                for j in 0..m {
                    c_mat[i * m + j] += ev[i] * ev[j].conj();
                }
            }
        }

        // Build polynomial coefficients
        // C(z) = sum_{k=-(m-1)}^{m-1} c_k z^k
        let poly_len = 2 * m - 1;
        let mut poly = vec![Complex64::new(0.0, 0.0); poly_len];
        for i in 0..m {
            for j in 0..m {
                let k = (i as isize) - (j as isize) + (m as isize - 1);
                poly[k as usize] += c_mat[i * m + j];
            }
        }

        // Find roots via companion matrix
        let roots = find_polynomial_roots(&poly)?;

        // The roots are pairs `z`, `1 / conj(z)`: the half with the smaller absolute values has one of
        // each pair, and those of the sources are the ones nearest to the unit circle.
        let mut inside = roots.clone();
        inside.sort_by(|a, b| a.norm().total_cmp(&b.norm()));
        inside.truncate(m - 1);
        let selected: Vec<Complex64> = inside.iter().rev().take(self.n_sources).copied().collect();

        // Convert roots to DOA angles
        let doa_estimates: Vec<f64> = selected
            .iter()
            .filter_map(|&z| {
                let phase = z.arg();
                let sin_theta = phase / (2.0 * PI * self.element_spacing);
                if sin_theta.abs() <= 1.0 {
                    Some(sin_theta.asin())
                } else {
                    None
                }
            })
            .collect();

        Ok(RootMUSICResult {
            doa_estimates,
            roots: selected,
            eigenvalues,
        })
    }
}

// ---------------------------------------------------------------------------
// Source number estimation via AIC/MDL
// ---------------------------------------------------------------------------

/// Estimate the number of sources using AIC and MDL criteria
///
/// Uses the eigenvalues of the covariance matrix to determine how many
/// eigenvalues are "significantly" above the noise floor.
///
/// # Arguments
///
/// * `eigenvalues` - Eigenvalues in descending order
/// * `n_snapshots` - Number of snapshots used for covariance estimation
pub fn estimate_num_sources(
    eigenvalues: &[f64],
    n_snapshots: usize,
) -> SignalResult<SourceNumberEstimate> {
    let m = eigenvalues.len();
    if m == 0 {
        return Err(SignalError::ValueError(
            "Eigenvalues must not be empty".to_string(),
        ));
    }
    if n_snapshots == 0 {
        return Err(SignalError::ValueError(
            "n_snapshots must be positive".to_string(),
        ));
    }

    let mut eigs = eigenvalues.to_vec();
    eigs.sort_by(|a, b| b.partial_cmp(a).unwrap_or(std::cmp::Ordering::Equal));
    // Clamp to positive
    for e in eigs.iter_mut() {
        if *e < 1e-14 {
            *e = 1e-14;
        }
    }

    let n = n_snapshots as f64;
    let mut aic_values = Vec::with_capacity(m);
    let mut mdl_values = Vec::with_capacity(m);

    for k in 0..m {
        let noise_eigs = &eigs[k..];
        let d = noise_eigs.len();

        let log_sum: f64 = noise_eigs.iter().map(|&e| e.ln()).sum::<f64>();
        let geom_mean = (log_sum / d as f64).exp();
        let arith_mean = noise_eigs.iter().sum::<f64>() / d as f64;

        let llr = if arith_mean > 1e-30 {
            let ratio = geom_mean / arith_mean;
            if ratio > 1e-30 {
                n * d as f64 * ratio.ln()
            } else {
                -n * d as f64 * 30.0
            }
        } else {
            0.0
        };

        let n_params = (k * (2 * m - k)) as f64;
        let aic = -2.0 * llr + 2.0 * n_params;
        let mdl = -llr + 0.5 * n.ln() * n_params;

        aic_values.push(aic);
        mdl_values.push(mdl);
    }

    let aic = find_min_idx(&aic_values);
    let mdl = find_min_idx(&mdl_values);

    Ok(SourceNumberEstimate {
        aic,
        mdl,
        aic_values,
        mdl_values,
        eigenvalues: eigs,
    })
}

// ---------------------------------------------------------------------------
// Internal helpers
// ---------------------------------------------------------------------------

/// ULA steering vector (fast, no error checking)
fn ula_steering_vector_fast(m: usize, theta_rad: f64, d: f64) -> Vec<Complex64> {
    let phase_inc = -2.0 * PI * d * theta_rad.sin();
    (0..m)
        .map(|k| {
            let ph = phase_inc * k as f64;
            Complex64::new(ph.cos(), ph.sin())
        })
        .collect()
}

/// Linearly spaced vector
fn linspace(start: f64, end: f64, n: usize) -> Vec<f64> {
    if n == 0 {
        return Vec::new();
    }
    if n == 1 {
        return vec![start];
    }
    let step = (end - start) / (n - 1) as f64;
    (0..n).map(|i| start + step * i as f64).collect()
}

/// Find the n_peaks largest peaks in a spectrum
fn find_peaks(spectrum: &[f64], grid: &[f64], n_peaks: usize) -> Vec<f64> {
    if spectrum.is_empty() || n_peaks == 0 {
        return Vec::new();
    }
    let n = spectrum.len();
    let mut peaks: Vec<(f64, f64)> = Vec::new();
    for i in 0..n {
        let prev = if i > 0 {
            spectrum[i - 1]
        } else {
            f64::NEG_INFINITY
        };
        let next = if i < n - 1 {
            spectrum[i + 1]
        } else {
            f64::NEG_INFINITY
        };
        if spectrum[i] >= prev && spectrum[i] >= next {
            peaks.push((spectrum[i], grid[i]));
        }
    }
    peaks.sort_by(|a, b| b.0.partial_cmp(&a.0).unwrap_or(std::cmp::Ordering::Equal));
    peaks
        .iter()
        .take(n_peaks)
        .map(|(_, angle)| *angle)
        .collect()
}

/// Find index of minimum value
fn find_min_idx(values: &[f64]) -> usize {
    values
        .iter()
        .enumerate()
        .min_by(|(_, a), (_, b)| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal))
        .map(|(i, _)| i)
        .unwrap_or(0)
}

/// Find roots of a polynomial via companion matrix eigenvalues
fn find_polynomial_roots(coeffs: &[Complex64]) -> SignalResult<Vec<Complex64>> {
    let descending: Vec<Complex64> = coeffs.iter().rev().copied().collect();
    crate::poly::roots_complex(&descending)
}

// ---------------------------------------------------------------------------
// Tests
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;

    /// Generate ULA snapshot data for a single source
    fn make_ula_snapshot(
        n_elements: usize,
        d: f64,
        theta_rad: f64,
        n_snapshots: usize,
        snr: f64,
    ) -> Vec<Vec<Complex64>> {
        let sv = ula_steering_vector_fast(n_elements, theta_rad, d);
        let noise_std = (1.0 / snr).sqrt();
        let mut rng_state: u64 = 42;

        (0..n_elements)
            .map(|m| {
                (0..n_snapshots)
                    .map(|k| {
                        let signal_phase = 2.0 * PI * 0.1 * k as f64;
                        let signal = Complex64::new(signal_phase.cos(), signal_phase.sin()) * sv[m];
                        rng_state = rng_state
                            .wrapping_mul(6364136223846793005)
                            .wrapping_add(1442695040888963407);
                        let nr =
                            ((rng_state >> 33) as f64 / u32::MAX as f64 - 0.5) * 2.0 * noise_std;
                        rng_state = rng_state
                            .wrapping_mul(6364136223846793005)
                            .wrapping_add(1442695040888963407);
                        let ni =
                            ((rng_state >> 33) as f64 / u32::MAX as f64 - 0.5) * 2.0 * noise_std;
                        signal + Complex64::new(nr, ni)
                    })
                    .collect()
            })
            .collect()
    }

    /// Generate ULA snapshot data for two sources
    fn make_two_source_snapshot(
        n_elements: usize,
        d: f64,
        theta1_rad: f64,
        theta2_rad: f64,
        n_snapshots: usize,
        snr: f64,
    ) -> Vec<Vec<Complex64>> {
        let sv1 = ula_steering_vector_fast(n_elements, theta1_rad, d);
        let sv2 = ula_steering_vector_fast(n_elements, theta2_rad, d);
        let noise_std = (1.0 / snr).sqrt();
        let mut rng_state: u64 = 12345;

        (0..n_elements)
            .map(|m| {
                (0..n_snapshots)
                    .map(|k| {
                        let phase1 = 2.0 * PI * 0.1 * k as f64;
                        let phase2 = 2.0 * PI * 0.17 * k as f64;
                        let s1 = Complex64::new(phase1.cos(), phase1.sin()) * sv1[m];
                        let s2 = Complex64::new(phase2.cos(), phase2.sin()) * sv2[m];
                        rng_state = rng_state
                            .wrapping_mul(6364136223846793005)
                            .wrapping_add(1442695040888963407);
                        let nr =
                            ((rng_state >> 33) as f64 / u32::MAX as f64 - 0.5) * 2.0 * noise_std;
                        rng_state = rng_state
                            .wrapping_mul(6364136223846793005)
                            .wrapping_add(1442695040888963407);
                        let ni =
                            ((rng_state >> 33) as f64 / u32::MAX as f64 - 0.5) * 2.0 * noise_std;
                        s1 + s2 + Complex64::new(nr, ni)
                    })
                    .collect()
            })
            .collect()
    }

    #[test]
    fn test_music_single_source() {
        let n_el = 8;
        let theta = 20.0_f64.to_radians();
        let data = make_ula_snapshot(n_el, 0.5, theta, 200, 30.0);
        let config = MUSICConfig {
            n_sources: 1,
            element_spacing: 0.5,
            n_scan: 720,
            ..Default::default()
        };
        let estimator = MUSICEstimator::new(n_el, config).expect("should create estimator");
        let result = estimator.estimate(&data).expect("should estimate");
        assert_eq!(result.doa_estimates.len(), 1);
        let est_deg = result.doa_estimates[0].to_degrees();
        let true_deg = theta.to_degrees();
        assert!(
            (est_deg - true_deg).abs() < 5.0,
            "MUSIC DOA error: estimated {:.2} deg, true {:.2} deg",
            est_deg,
            true_deg
        );
    }

    #[test]
    fn test_music_two_sources() {
        let n_el = 12;
        let theta1 = 10.0_f64.to_radians();
        let theta2 = -20.0_f64.to_radians();
        let data = make_two_source_snapshot(n_el, 0.5, theta1, theta2, 500, 50.0);
        let config = MUSICConfig {
            n_sources: 2,
            element_spacing: 0.5,
            n_scan: 720,
            ..Default::default()
        };
        let estimator = MUSICEstimator::new(n_el, config).expect("should create estimator");
        let result = estimator.estimate(&data).expect("should estimate");
        assert_eq!(result.doa_estimates.len(), 2);

        // Check that both sources are found (within tolerance)
        let mut found1 = false;
        let mut found2 = false;
        for &est in &result.doa_estimates {
            if (est - theta1).abs() < 0.1 {
                found1 = true;
            }
            if (est - theta2).abs() < 0.1 {
                found2 = true;
            }
        }
        assert!(
            found1,
            "Should find source 1 at {:.1} deg, got {:?}",
            theta1.to_degrees(),
            result
                .doa_estimates
                .iter()
                .map(|x| x.to_degrees())
                .collect::<Vec<_>>()
        );
        assert!(
            found2,
            "Should find source 2 at {:.1} deg, got {:?}",
            theta2.to_degrees(),
            result
                .doa_estimates
                .iter()
                .map(|x| x.to_degrees())
                .collect::<Vec<_>>()
        );
    }

    #[test]
    fn test_music_validation() {
        let config = MUSICConfig {
            n_sources: 1,
            ..Default::default()
        };
        assert!(MUSICEstimator::new(1, config.clone()).is_err());

        let bad_config = MUSICConfig {
            n_sources: 0,
            ..Default::default()
        };
        assert!(MUSICEstimator::new(4, bad_config).is_err());

        let bad_config2 = MUSICConfig {
            n_sources: 4,
            ..Default::default()
        };
        assert!(MUSICEstimator::new(4, bad_config2).is_err());
    }

    #[test]
    fn test_music_eigenvalues_descending() {
        let n_el = 8;
        let data = make_ula_snapshot(n_el, 0.5, 0.2, 200, 20.0);
        let config = MUSICConfig {
            n_sources: 1,
            element_spacing: 0.5,
            n_scan: 100,
            ..Default::default()
        };
        let estimator = MUSICEstimator::new(n_el, config).expect("should create estimator");
        let result = estimator.estimate(&data).expect("should estimate");
        // Eigenvalues should be in descending order
        for i in 1..result.eigenvalues.len() {
            assert!(
                result.eigenvalues[i] <= result.eigenvalues[i - 1] + 1e-10,
                "Eigenvalues not descending at index {}: {} > {}",
                i,
                result.eigenvalues[i],
                result.eigenvalues[i - 1]
            );
        }
    }

    #[test]
    fn test_source_number_estimation_aic_mdl() {
        // 2 large eigenvalues, 6 small (noise)
        let eigs = vec![100.0, 80.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0];
        let est = estimate_num_sources(&eigs, 200).expect("should estimate");
        assert!(
            est.aic <= 3,
            "AIC should estimate <=3 sources, got {}",
            est.aic
        );
        assert!(
            est.mdl <= 3,
            "MDL should estimate <=3 sources, got {}",
            est.mdl
        );
    }

    #[test]
    fn test_source_number_estimation_validation() {
        assert!(estimate_num_sources(&[], 100).is_err());
        assert!(estimate_num_sources(&[1.0], 0).is_err());
    }

    #[test]
    fn test_root_music_single_source() {
        let n_el = 8;
        let theta = 15.0_f64.to_radians();
        let data = make_ula_snapshot(n_el, 0.5, theta, 500, 50.0);
        let rm = RootMUSIC::new(n_el, 1, 0.5).expect("should create Root-MUSIC");
        let result = rm.estimate(&data).expect("should estimate");
        assert!(
            !result.doa_estimates.is_empty(),
            "Root-MUSIC should produce at least one DOA estimate"
        );
        let est_deg = result.doa_estimates[0].to_degrees();
        let true_deg = theta.to_degrees();
        assert!(
            (est_deg - true_deg).abs() < 1.0,
            "Root-MUSIC DOA error: est={:.2} deg, true={:.2} deg",
            est_deg,
            true_deg
        );
    }

    #[test]
    fn test_root_music_validation() {
        assert!(RootMUSIC::new(1, 1, 0.5).is_err());
        assert!(RootMUSIC::new(4, 0, 0.5).is_err());
        assert!(RootMUSIC::new(4, 4, 0.5).is_err());
        assert!(RootMUSIC::new(4, 1, 0.0).is_err());
    }
}
