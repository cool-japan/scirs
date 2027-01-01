//! Wavelet transform implementations for WASM
//!
//! Provides Discrete Wavelet Transform (DWT) and Continuous Wavelet Transform (CWT)
//! for signal analysis in browser/Node.js environments.
//!
//! The discrete transforms are those of scirs2-signal: a level turns `n` samples into
//! `(n + filter length - 1) / 2` approximation and as many detail coefficients, and the inverse
//! gives the samples back for every wavelet, padding mode and length.

use crate::error::{WasmError, WasmResult};
use scirs2_signal::dwt::{extend_signal, Wavelet, WaveletFilters};

// ─── Public enums and structs ─────────────────────────────────────────────────

/// Wavelet family selection
#[non_exhaustive]
#[derive(Debug, Clone, PartialEq)]
pub enum WaveletFamily {
    /// Haar wavelet (simplest orthogonal wavelet)
    Haar,
    /// Daubechies wavelets (even filter length N = 2 to 40)
    Daubechies(u8),
    /// Symlet wavelets (even filter length N = 4 to 40)
    Symlet(u8),
    /// Coiflet wavelets (order 1 to 5, with filters of the length 6 * order)
    Coiflet(u8),
    /// Biorthogonal spline wavelets (orders of the reconstruction and of the decomposition)
    Biorthogonal(u8, u8),
    /// Mexican Hat (Ricker wavelet) — CWT only
    MexicanHat,
    /// Morlet wavelet (ω₀ = 6) — CWT only
    Morlet,
}

/// Boundary extension mode for DWT
#[non_exhaustive]
#[derive(Debug, Clone, PartialEq, Default)]
pub enum PaddingMode {
    /// Periodic / wrap-around extension (default)
    #[default]
    Periodic,
    /// Symmetric extension, which repeats the edge
    Symmetric,
    /// Zero-padding
    ZeroPad,
}

/// Configuration for Discrete Wavelet Transform
#[derive(Debug, Clone)]
pub struct DwtConfig {
    /// Wavelet family to use
    pub family: WaveletFamily,
    /// Number of decomposition levels
    pub n_levels: usize,
    /// Boundary extension mode
    pub mode: PaddingMode,
}

impl Default for DwtConfig {
    fn default() -> Self {
        DwtConfig {
            family: WaveletFamily::Daubechies(4),
            n_levels: 3,
            mode: PaddingMode::Periodic,
        }
    }
}

/// Result of a 1-D DWT decomposition
#[derive(Debug, Clone)]
pub struct DwtResult {
    /// Approximation coefficients (coarsest level)
    pub approximation: Vec<f64>,
    /// Detail coefficients — `details[0]` = first (finest) level
    pub details: Vec<Vec<f64>>,
    /// Length of the original signal
    pub n_original: usize,
}

/// Result of a single-level 2-D DWT
#[derive(Debug, Clone)]
pub struct Dwt2dResult {
    /// Low-low (approximation)
    pub ll: Vec<Vec<f64>>,
    /// Low-high (horizontal detail)
    pub lh: Vec<Vec<f64>>,
    /// High-low (vertical detail)
    pub hl: Vec<Vec<f64>>,
    /// High-high (diagonal detail)
    pub hh: Vec<Vec<f64>>,
}

// ─── Filter helpers ───────────────────────────────────────────────────────────

/// Return the filters of the given family.
fn get_filters(family: &WaveletFamily) -> WasmResult<WaveletFilters> {
    let half = |length: u8, name: &str| {
        if length.is_multiple_of(2) {
            Ok(usize::from(length / 2))
        } else {
            Err(WasmError::InvalidParameter(format!(
                "{name} filters have an even length, got {length}"
            )))
        }
    };
    let wavelet = match *family {
        WaveletFamily::Haar => Wavelet::Haar,
        WaveletFamily::Daubechies(n) => Wavelet::DB(half(n, "Daubechies")?),
        WaveletFamily::Symlet(n) => Wavelet::Sym(half(n, "Symlet")?),
        WaveletFamily::Coiflet(n) => Wavelet::Coif(usize::from(n)),
        WaveletFamily::Biorthogonal(p, q) => Wavelet::BiorNrNd {
            nr: usize::from(p),
            nd: usize::from(q),
        },
        WaveletFamily::MexicanHat | WaveletFamily::Morlet => {
            return Err(WasmError::InvalidParameter(
                "MexicanHat and Morlet are CWT-only wavelets; not supported for DWT".to_string(),
            ))
        }
    };
    wavelet
        .filters()
        .map_err(|e| WasmError::InvalidParameter(e.to_string()))
}

// ─── 1-D operations ──────────────────────────────────────────────────────────

/// One level of the decomposition: approximation and detail.
///
/// `approx[i]` is the sum of `dec_lo[k] * signal[2 * i + 1 - k]`, where the padding provides the
/// samples outside of the signal.
fn analyse(
    signal: &[f64],
    filters: &WaveletFilters,
    mode: &PaddingMode,
) -> WasmResult<(Vec<f64>, Vec<f64>)> {
    let length = filters.dec_lo.len();
    let mode = match mode {
        PaddingMode::Periodic => "periodic",
        PaddingMode::Symmetric => "symmetric",
        PaddingMode::ZeroPad => "zero",
    };
    let extended = extend_signal(signal, length, mode)
        .map_err(|e| WasmError::ComputationError(e.to_string()))?;
    let filtered = |filter: &[f64]| -> Vec<f64> {
        extended[1..]
            .windows(length)
            .step_by(2)
            .take((signal.len() + length - 1) / 2)
            .map(|window| {
                let products = window.iter().zip(filter.iter().rev());
                products.map(|(x, h)| x * h).sum()
            })
            .collect()
    };
    Ok((filtered(&filters.dec_lo), filtered(&filters.dec_hi)))
}

/// The inverse of `analyse`. For a signal of odd length the result has one sample more than the
/// signal had: the coefficients do not tell the two cases apart.
fn synthesise(approx: &[f64], detail: &[f64], filters: &WaveletFilters) -> WasmResult<Vec<f64>> {
    let length = filters.rec_lo.len();
    let count = detail.len();
    // The approximation comes from a coarser level, where an odd length was not known either
    if approx.len() != count && approx.len() != count + 1 {
        return Err(WasmError::InvalidParameter(format!(
            "{} approximation and {count} detail coefficients do not belong together",
            approx.len()
        )));
    }
    if 2 * count < length {
        return Err(WasmError::InvalidParameter(format!(
            "A filter of {length} elements needs at least {} coefficients, got {count}",
            length / 2
        )));
    }
    let mut sum = vec![0.0_f64; 2 * count + length];
    for (i, (a, d)) in approx.iter().zip(detail).enumerate() {
        let taps = filters.rec_lo.iter().zip(&filters.rec_hi);
        for (target, (low, high)) in sum[2 * i..].iter_mut().zip(taps) {
            *target += a * low + d * high;
        }
    }
    // Decomposition and reconstruction together delay the signal by `length - 2` samples
    sum.drain(..length - 2);
    sum.truncate(2 * count + 2 - length);
    Ok(sum)
}

// ─── Public DWT API ───────────────────────────────────────────────────────────

/// One-dimensional multi-level DWT decomposition.
pub fn dwt_1d(signal: &[f64], config: &DwtConfig) -> WasmResult<DwtResult> {
    if signal.is_empty() {
        return Err(WasmError::InvalidParameter(
            "Signal must not be empty".to_string(),
        ));
    }

    let filters = get_filters(&config.family)?;
    let n_original = signal.len();
    let mut approx = signal.to_vec();
    let mut details = Vec::with_capacity(config.n_levels);

    for _ in 0..config.n_levels {
        if approx.len() < 2 {
            break;
        }
        let (low, high) = analyse(&approx, &filters, &config.mode)?;
        approx = low;
        details.push(high);
    }

    Ok(DwtResult {
        approximation: approx,
        details,
        n_original,
    })
}

/// One-dimensional multi-level IDWT reconstruction.
pub fn idwt_1d(result: &DwtResult, config: &DwtConfig) -> WasmResult<Vec<f64>> {
    let filters = get_filters(&config.family)?;
    let mut approx = result.approximation.clone();

    // Reconstruct from coarsest detail to finest (reverse of decomposition).
    for detail in result.details.iter().rev() {
        approx = synthesise(&approx, detail, &filters)?;
    }

    if approx.len() != result.n_original && approx.len() != result.n_original + 1 {
        return Err(WasmError::InvalidParameter(format!(
            "The coefficients give {} samples, not {}",
            approx.len(),
            result.n_original
        )));
    }
    approx.truncate(result.n_original);
    Ok(approx)
}

/// Full wavelet decomposition: returns `[approx, detail_{n}, ..., detail_1]`.
pub fn wavedec(
    signal: &[f64],
    family: &WaveletFamily,
    n_levels: usize,
) -> WasmResult<Vec<Vec<f64>>> {
    let config = DwtConfig {
        family: family.clone(),
        n_levels,
        mode: PaddingMode::Periodic,
    };
    let result = dwt_1d(signal, &config)?;
    let mut out = Vec::with_capacity(1 + result.details.len());
    out.push(result.approximation);
    out.extend(result.details.into_iter().rev());
    Ok(out)
}

/// Wavelet reconstruction from `wavedec` output.
///
/// A signal of odd length comes back with one sample more, as the coefficients do not hold its
/// length; `idwt_1d` knows it.
pub fn waverec(coeffs: &[Vec<f64>], family: &WaveletFamily) -> WasmResult<Vec<f64>> {
    let Some((approx, details)) = coeffs.split_first() else {
        return Err(WasmError::InvalidParameter(
            "coeffs must not be empty".to_string(),
        ));
    };
    let filters = get_filters(family)?;
    // coeffs = [approx, detail_n, ..., detail_1]  (coarsest detail is first)
    details.iter().try_fold(approx.clone(), |approx, detail| {
        synthesise(&approx, detail, &filters)
    })
}

// ─── 2-D DWT ─────────────────────────────────────────────────────────────────

type Rows = Vec<Vec<f64>>;

/// Swap rows and columns; all rows have the same length.
fn transposed(rows: &[Vec<f64>]) -> Vec<Vec<f64>> {
    let cols = rows.first().map_or(0, Vec::len);
    (0..cols)
        .map(|c| rows.iter().map(|row| row[c]).collect())
        .collect()
}

/// Single-level 2-D DWT: apply 1-D DWT along rows then columns.
pub fn dwt_2d(image: &[Vec<f64>], config: &DwtConfig) -> WasmResult<Dwt2dResult> {
    if image.is_empty() || image[0].is_empty() {
        return Err(WasmError::InvalidParameter(
            "Image must not be empty".to_string(),
        ));
    }
    if image.iter().any(|row| row.len() != image[0].len()) {
        return Err(WasmError::InvalidParameter(
            "All rows of the image must have the same length".to_string(),
        ));
    }
    let filters = get_filters(&config.family)?;
    let split = |rows: &[Vec<f64>]| -> WasmResult<(Rows, Rows)> {
        let bands: WasmResult<Vec<_>> = rows
            .iter()
            .map(|row| analyse(row, &filters, &config.mode))
            .collect();
        Ok(bands?.into_iter().unzip())
    };

    let (row_lo, row_hi) = split(image)?;
    let (ll, hl) = split(&transposed(&row_lo))?;
    let (lh, hh) = split(&transposed(&row_hi))?;
    Ok(Dwt2dResult {
        ll: transposed(&ll),
        lh: transposed(&lh),
        hl: transposed(&hl),
        hh: transposed(&hh),
    })
}

/// The inverse of `dwt_2d`. An axis of odd length comes back with one sample more.
pub fn idwt_2d(result: &Dwt2dResult, config: &DwtConfig) -> WasmResult<Vec<Vec<f64>>> {
    let (rows, cols) = (result.ll.len(), result.ll.first().map_or(0, Vec::len));
    let fits =
        |band: &Vec<Vec<f64>>| band.len() == rows && band.iter().all(|row| row.len() == cols);
    if ![&result.ll, &result.lh, &result.hl, &result.hh]
        .into_iter()
        .all(fits)
    {
        return Err(WasmError::InvalidParameter(
            "The four subbands must have the same shape".to_string(),
        ));
    }
    let filters = get_filters(&config.family)?;
    let merge = |low: &[Vec<f64>], high: &[Vec<f64>]| -> WasmResult<Vec<Vec<f64>>> {
        low.iter()
            .zip(high)
            .map(|(low, high)| synthesise(low, high, &filters))
            .collect()
    };
    let row_lo = transposed(&merge(&transposed(&result.ll), &transposed(&result.hl))?);
    let row_hi = transposed(&merge(&transposed(&result.lh), &transposed(&result.hh))?);
    merge(&row_lo, &row_hi)
}

// ─── CWT ──────────────────────────────────────────────────────────────────────

/// Sample the real part of the scaled and translated wavelet kernel.
fn wavelet_kernel(wavelet: &WaveletFamily, scale: f64, len: usize) -> WasmResult<Vec<f64>> {
    let half = (len as f64 - 1.0) / 2.0;
    let inv_sqrt_s = 1.0 / scale.sqrt();

    match wavelet {
        WaveletFamily::MexicanHat => Ok((0..len)
            .map(|i| {
                let t = (i as f64 - half) / scale;
                let t2 = t * t;
                inv_sqrt_s * (1.0 - t2) * (-t2 / 2.0).exp()
            })
            .collect()),
        WaveletFamily::Morlet => {
            const OMEGA0: f64 = 6.0;
            Ok((0..len)
                .map(|i| {
                    let t = (i as f64 - half) / scale;
                    let t2 = t * t;
                    inv_sqrt_s * (OMEGA0 * t).cos() * (-t2 / 2.0).exp()
                })
                .collect())
        }
        _ => Err(WasmError::InvalidParameter(
            "CWT only supports MexicanHat and Morlet wavelets".to_string(),
        )),
    }
}

/// Continuous Wavelet Transform — returns a `scales × time` matrix.
pub fn cwt(signal: &[f64], wavelet: &WaveletFamily, scales: &[f64]) -> WasmResult<Vec<Vec<f64>>> {
    if signal.is_empty() {
        return Err(WasmError::InvalidParameter(
            "Signal must not be empty".to_string(),
        ));
    }
    if scales.is_empty() {
        return Err(WasmError::InvalidParameter(
            "Scales must not be empty".to_string(),
        ));
    }

    let n = signal.len();
    let mut result = Vec::with_capacity(scales.len());

    for &scale in scales {
        if scale <= 0.0 {
            return Err(WasmError::InvalidParameter(format!(
                "Scale must be positive, got {scale}"
            )));
        }
        let kernel_len = ((10.0 * scale) as usize).min(n).max(3);
        let kernel = wavelet_kernel(wavelet, scale, kernel_len)?;

        let k = kernel.len();
        let full_len = n + k - 1;
        let mut conv = vec![0.0_f64; full_len];
        for (i, &s) in signal.iter().enumerate() {
            for (j, &h) in kernel.iter().enumerate() {
                conv[i + j] += s * h;
            }
        }
        // Take central n samples
        let start = (k - 1) / 2;
        let end = (start + n).min(conv.len());
        let mut row = conv[start..end].to_vec();
        row.resize(n, 0.0);
        result.push(row);
    }

    Ok(result)
}

/// Compute scalogram power |CWT|² per (scale, time) cell.
pub fn scalogram_power(cwt_result: &[Vec<f64>]) -> Vec<Vec<f64>> {
    cwt_result
        .iter()
        .map(|row| row.iter().map(|&v| v * v).collect())
        .collect()
}

// ─── Tests ────────────────────────────────────────────────────────────────────

#[cfg(test)]
mod tests {
    use super::*;
    use std::f64::consts::{PI, SQRT_2};

    fn rmse(a: &[f64], b: &[f64]) -> f64 {
        let n = a.len().min(b.len());
        assert!(n > 0, "Cannot compute RMSE of empty slices");
        let mse: f64 = a[..n]
            .iter()
            .zip(b[..n].iter())
            .map(|(x, y)| (x - y).powi(2))
            .sum::<f64>()
            / n as f64;
        mse.sqrt()
    }

    fn sine_wave(n: usize, freq: f64, sample_rate: f64) -> Vec<f64> {
        (0..n)
            .map(|i| (2.0 * PI * freq * i as f64 / sample_rate).sin())
            .collect()
    }

    #[test]
    fn test_haar_dwt_approx_is_mean_of_pairs() {
        // Haar level-1 approximation: cA[k] = (x[2k] + x[2k+1]) / sqrt(2)
        let signal: Vec<f64> = (0..8).map(|i| i as f64).collect();
        let config = DwtConfig {
            family: WaveletFamily::Haar,
            n_levels: 1,
            mode: PaddingMode::Periodic,
        };
        let result = dwt_1d(&signal, &config).expect("DWT failed");
        let approx = &result.approximation;
        assert_eq!(approx.len(), 4);
        for k in 0..4 {
            let expected = (signal[2 * k] + signal[2 * k + 1]) / SQRT_2;
            assert!(
                (approx[k] - expected).abs() < 1e-10,
                "approx[{k}] = {}, expected {}",
                approx[k],
                expected
            );
        }
    }

    #[test]
    fn test_dwt_idwt_roundtrip_sine() {
        let signal = sine_wave(256, 10.0, 256.0);
        let config = DwtConfig {
            family: WaveletFamily::Haar,
            n_levels: 3,
            mode: PaddingMode::Periodic,
        };
        let dwt_result = dwt_1d(&signal, &config).expect("DWT failed");
        let reconstructed = idwt_1d(&dwt_result, &config).expect("IDWT failed");

        assert_eq!(reconstructed.len(), signal.len());
        let err = rmse(&signal, &reconstructed);
        assert!(err < 0.01, "RMSE too large: {err}");
    }

    #[test]
    fn test_wavedec_waverec_roundtrip() {
        let signal = sine_wave(128, 5.0, 128.0);
        let family = WaveletFamily::Haar;
        let n_levels = 3;

        let coeffs = wavedec(&signal, &family, n_levels).expect("wavedec failed");
        assert_eq!(
            coeffs.len(),
            n_levels + 1,
            "Expected n_levels+1 coefficient arrays"
        );

        let rec = waverec(&coeffs, &family).expect("waverec failed");
        assert_eq!(rec.len(), signal.len());
        let err = rmse(&signal, &rec);
        assert!(err < 0.01, "waverec RMSE too large: {err}");
    }

    #[test]
    fn test_cwt_high_energy_at_matching_scale() {
        // A 10 Hz sine at 256 Hz sample rate → period ≈ 25.6 samples → scale ≈ 13
        let n = 256;
        let signal = sine_wave(n, 10.0, 256.0);
        let scales: Vec<f64> = vec![5.0, 13.0, 26.0, 50.0];
        let cwt_result = cwt(&signal, &WaveletFamily::MexicanHat, &scales).expect("CWT failed");
        let power = scalogram_power(&cwt_result);

        // Total power at scale ≈ 13 should be larger than at scale 50
        let energy_13: f64 = power[1].iter().sum();
        let energy_50: f64 = power[3].iter().sum();
        assert!(
            energy_13 > energy_50,
            "Expected more energy at matching scale 13 vs 50; {energy_13} vs {energy_50}"
        );
    }

    #[test]
    fn test_dwt_2d_output_shape() {
        let rows = 8;
        let cols = 8;
        let image: Vec<Vec<f64>> = (0..rows)
            .map(|r| (0..cols).map(|c| (r * cols + c) as f64).collect())
            .collect();
        let config = DwtConfig {
            family: WaveletFamily::Haar,
            n_levels: 1,
            mode: PaddingMode::Periodic,
        };
        let result = dwt_2d(&image, &config).expect("DWT 2D failed");
        assert_eq!(result.ll.len(), rows / 2);
        assert_eq!(result.ll[0].len(), cols / 2);
    }

    #[test]
    fn test_db4_dwt_roundtrip() {
        let signal = sine_wave(256, 8.0, 256.0);
        let config = DwtConfig {
            family: WaveletFamily::Daubechies(4),
            n_levels: 2,
            mode: PaddingMode::Periodic,
        };
        let res = dwt_1d(&signal, &config).expect("DWT failed");
        let rec = idwt_1d(&res, &config).expect("IDWT failed");
        assert_eq!(rec.len(), signal.len());
        let err = rmse(&signal, &rec);
        assert!(err < 0.01, "DB4 RMSE: {err}");
    }

    #[test]
    fn test_haar_energy_conservation() {
        // Energy in wavelet domain should equal energy in signal domain (Parseval)
        let signal = sine_wave(64, 4.0, 64.0);
        let energy_signal: f64 = signal.iter().map(|&x| x * x).sum();

        let config = DwtConfig {
            family: WaveletFamily::Haar,
            n_levels: 3,
            mode: PaddingMode::Periodic,
        };
        let res = dwt_1d(&signal, &config).expect("DWT");
        let energy_approx: f64 = res.approximation.iter().map(|&x| x * x).sum();
        let energy_details: f64 = res
            .details
            .iter()
            .flat_map(|d| d.iter())
            .map(|&x| x * x)
            .sum();
        let energy_wavelet = energy_approx + energy_details;

        // Within 5% (periodic boundary introduces small artefacts)
        let ratio = energy_wavelet / energy_signal;
        assert!(
            (ratio - 1.0).abs() < 0.05,
            "Energy ratio = {ratio} (expected ≈ 1.0)"
        );
    }

    fn families() -> Vec<WaveletFamily> {
        vec![
            WaveletFamily::Haar,
            WaveletFamily::Daubechies(4),
            WaveletFamily::Daubechies(6),
            WaveletFamily::Daubechies(8),
            WaveletFamily::Symlet(10),
            WaveletFamily::Coiflet(1),
            WaveletFamily::Coiflet(3),
            WaveletFamily::Biorthogonal(2, 2),
            WaveletFamily::Biorthogonal(6, 8),
        ]
    }

    const MODES: [PaddingMode; 3] = [
        PaddingMode::Periodic,
        PaddingMode::Symmetric,
        PaddingMode::ZeroPad,
    ];

    fn assert_close(found: &[f64], expected: &[f64]) {
        assert_eq!(found.len(), expected.len());
        for (a, b) in found.iter().zip(expected) {
            assert!((a - b).abs() < 1e-7, "{found:?} instead of {expected:?}");
        }
    }

    /// Reference: numpy.pad and numpy.convolve with the filters of db2
    #[test]
    fn dwt_follows_the_definition() {
        let signal = [3.0, 1.0, -2.0, 4.0, 0.0, 5.0, 7.0];
        let expected = [
            [
                [3.91447129, 0.09473435, 3.57020908, 8.42522221, -0.36284458],
                [2.63895843, -0.68172279, 3.66494343, 2.22534587, -0.8365163],
            ],
            [
                [3.53553391, 0.09473435, 3.57020908, 10.35707386, 4.84572194],
                [1.22474487, -0.68172279, 3.66494343, 1.70770778, 1.35415439],
            ],
            [
                [2.99251182, 0.09473435, 3.57020908, 6.97633347, -0.90586666],
                [
                    -0.80184113,
                    -0.68172279,
                    3.66494343,
                    2.61357444,
                    -3.38074039,
                ],
            ],
        ];
        for (mode, [low, high]) in MODES.into_iter().zip(expected) {
            let config = DwtConfig {
                family: WaveletFamily::Daubechies(4),
                n_levels: 1,
                mode,
            };
            let result = dwt_1d(&signal, &config).expect("dwt_1d");
            assert_close(&result.approximation, &low);
            assert_close(&result.details[0], &high);
        }
    }

    #[test]
    fn every_length_comes_back() {
        for family in families() {
            for mode in MODES {
                for n in 2..45 {
                    let signal: Vec<f64> = (0..n).map(|i| ((i * i * 37) % 101) as f64).collect();
                    let config = DwtConfig {
                        family: family.clone(),
                        n_levels: 3,
                        mode: mode.clone(),
                    };
                    let result = dwt_1d(&signal, &config).expect("dwt_1d");
                    assert_close(&idwt_1d(&result, &config).expect("idwt_1d"), &signal);
                }
            }
            let signal: Vec<f64> = (0..37).map(|i| ((i * i * 37) % 101) as f64).collect();
            let coeffs = wavedec(&signal, &family, 3).expect("wavedec");
            let restored = waverec(&coeffs, &family).expect("waverec");
            assert_eq!(restored.len(), 38);
            assert_close(&restored[..37], &signal);
        }
    }

    #[test]
    fn images_come_back() {
        let image: Vec<Vec<f64>> = (0..12)
            .map(|r| {
                (0..17)
                    .map(|c| ((r * r * 37 + c * 29) % 101) as f64)
                    .collect()
            })
            .collect();
        for family in families() {
            for mode in MODES {
                let config = DwtConfig {
                    family: family.clone(),
                    n_levels: 1,
                    mode,
                };
                let result = dwt_2d(&image, &config).expect("dwt_2d");
                let restored = idwt_2d(&result, &config).expect("idwt_2d");
                assert_eq!(restored.len(), 12);
                for (found, expected) in restored.iter().zip(&image) {
                    assert_close(&found[..17], expected);
                }
            }
        }
        assert!(dwt_2d(&[vec![1.0, 2.0], vec![1.0]], &DwtConfig::default()).is_err());
    }

    #[test]
    fn unknown_wavelets_are_errors() {
        for family in [
            WaveletFamily::Daubechies(5),
            WaveletFamily::Coiflet(9),
            WaveletFamily::Biorthogonal(7, 7),
        ] {
            assert!(wavedec(&[1.0; 16], &family, 1).is_err());
        }
    }

    #[test]
    fn cwt_of_two_samples() {
        let result = cwt(&[1.0, 2.0], &WaveletFamily::Morlet, &[1.0]).expect("cwt");
        assert_eq!(result[0].len(), 2);
    }
}
