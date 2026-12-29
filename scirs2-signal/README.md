# scirs2-signal

[![crates.io](https://img.shields.io/crates/v/scirs2-signal.svg)](https://crates.io/crates/scirs2-signal)
[![License](https://img.shields.io/badge/license-Apache--2.0-blue.svg)](../LICENSE)
[![Documentation](https://img.shields.io/docsrs/scirs2-signal)](https://docs.rs/scirs2-signal)
[![Status](https://img.shields.io/badge/status-stable-brightgreen)]()
[![Version](https://img.shields.io/badge/version-0.6.8-green)]()

**Signal processing for Rust** — part of the [SciRS2](https://github.com/cool-japan/scirs) scientific computing ecosystem.

`scirs2-signal` provides a comprehensive signal processing toolkit modelled after SciPy's `signal` module, going considerably further: matched filtering, CFAR detection, a full Kalman filter family (standard/EKF/UKF/ensemble/information/particle), MFCC and cepstral analysis, EMD/HHT, compressed sensing (OMP/basis pursuit/LASSO/CoSaMP), blind source separation (ICA/BSS, NMF audio), and system identification (ARX, N4SID). Note: the Kalman, compressed-sensing, and BSS modules, plus a class-based `ShortTimeFFT`-style STFT port, existed as source since earlier releases but had no `mod` declaration anywhere in `lib.rs` — they were only wired into the compiled crate as of v0.6.5 (see below); matched filtering/CFAR (`radar`) was in the same position.

**v0.6.8:** a part of the crate was compared with SciPy, PyWavelets and exact properties, and repaired. `CHANGELOG.md` `[0.6.8]` names each function, what it returned before, and where the conventions differ. **Wavelet coefficients that were stored with 0.6.7 or older must not be fed to the inverse transforms of 0.6.8**: filters, lengths and scale differ.

| Compared | With |
|---|---|
| Filter designs (`butter`, `cheby1`, `cheby2`, `ellip`, `bessel`, `firwin`, `remez`), `lfilter`, `filtfilt`, `savgol_filter` | SciPy, gains at the edges |
| Windows of `get_window`, `periodogram`, `welch`, `spectrogram`, `stft`, Lomb-Scargle, multitaper, `czt`, `goertzel` | SciPy, exact sums |
| `convolve` and `correlate` in one dimension, splines, `resample`, `resample_poly`, `decimate`, waveforms, `hilbert`, detrending | SciPy |
| `lsim`, `step_response`, `impulse_response`, `bode`, conversions of transfer functions to state space, Gramians | SciPy |
| Discrete, stationary, packet and dual-tree wavelet transforms and their filters | PyWavelets, reconstruction |

**Compared, but not repaired in 0.6.8:** Kalman filters, deconvolution, interpolation of gaps, `denoise_enhanced`, the parallel filters, `tv`, `nlm`, modulation, phase estimation, system identification and parametric spectra, and the connections and analysis in `lti`. Of these functions, 164 were right (`kalman_filter`, the extended, unscented and particle filters, `arx_estimate`, `rls_estimate`, most thresholds, polynomial and spline interpolation among them), 108 were wrong for all or for some arguments, and the comparison left 12 open. The wrong ones are listed with a way round under "Known issues" in the CHANGELOG; among them are all functions for deconvolution, `tv` and `nlm`, and most of those in `filter::parallel`.

**Not compared yet**, about 640 of the 1,120 public functions: beamforming, blind source separation, compressed sensing, feature extraction, radar, signal quality, most of modal analysis, higher-order spectra, `neural_audio`, `simd_advanced`, the validation modules, and single functions in the other modules. They have unit tests only, and these do not show that a result is right. Check a result with a signal whose answer you know before you rely on it.

**v0.6.3:** fixed two correctness bugs — `eigenvalues_francis_qr` (`src/phase_estimation/esprit.rs`, used by ESPRIT phase estimation) had a wrong bulge-term index and a right-multiply loop one row short in its double-shift QR, letting eigenvalues silently drift from the input matrix's; and `n4sid_estimate` (`src/system_identification/n4sid.rs`) now solves its least-squares steps through an SVD-based minimum-norm solve (new `pseudoinverse_product`) instead of normal equations, which previously returned silently-bogus huge-norm solutions for rank-deficient (non-persistently-exciting) inputs instead of erroring.

**v0.6.4:** `oxifft`'s `threading` (rayon) feature is no longer enabled by default on `wasm32-unknown-unknown` — `oxifft` is now declared via target-gated `[target.'cfg(...)'.dependencies]` tables, resolving a hard `compile_error!` that `oxifft` 0.4.1 added for that combination.

**v0.6.5:** wired 83 previously-orphaned-but-real files back into the crate (see `wire_files.txt` at the crate root) — a full Kalman filter family (standard/extended/unscented/ensemble/information/particle, `src/kalman/`), a BSS/ICA toolkit (`src/bss/`), compressed-sensing sparse recovery (OMP/basis-pursuit/LASSO/CoSaMP, `src/compressed_sensing/`), time-series feature extraction (`src/features/`), and a SciPy-`ShortTimeFFT`-class STFT port (`src/stft/`) — none of which had any wired equivalent anywhere in the crate before this release. Also deleted ~167 unreachable legacy/duplicate files (541 total `.rs` files in `src/`, 255 unreachable — 47%, not the ~82 previously estimated): six mutually-redundant Lomb-Scargle validation suites, five competing WPT validation suites, four independent copies of the sparse-recovery algorithm family, three redundant synchrosqueezed-transform implementations, and several half-finished `splitrs`-style refactors never wired into `lib.rs`. **One casualty of the cleanup**: `mir.rs` (the crate's only Music Information Retrieval implementation — beat tracking, tempo estimation, key detection, tonal centroid, self-similarity structural segmentation) was deleted with no surviving equivalent wired anywhere. CQT-based chroma (`cqt::chromagram`) and spectral-flux onset detection (`streaming::spectral_analysis::SpectralFlux`) remain available and unaffected, but the rest of the former MIR feature set is not currently implemented (see the MIR section below and `TODO.md`).

---

**0.6.6:** the system-identification residual tests (whiteness, independence, normality, cross-correlation), the multitaper F-test tail and the `sysid_enhanced::statistics` chi-square p-values (`ljung_box_test`, `jarque_bera_test`) are exact, and the confidence-interval critical values of recursive identification and ARMA estimation use `norm_isf(alpha/2)` from `scirs2_core::numeric`. See CHANGELOG.md `[0.6.6]`.

## Overview

Signal processing tasks range from basic filtering and spectral analysis through advanced topics such as sparse recovery, time-frequency representations, source separation, and system identification. `scirs2-signal` covers the full spectrum in a unified, type-safe Rust API with no C or Fortran dependencies.

---

## Feature List (v0.6.8)

### Filter Design & Application
- **IIR filters**: Butterworth, Chebyshev I/II, Elliptic, Bessel — analog prototype design and digital transformation
- **FIR filters**: window method (Hamming, Hann, Blackman, Kaiser, flat-top and others), Parks-McClellan / Remez exchange algorithm
- **Zero-phase filtering**: `filtfilt` (forward-backward) with odd extension at the ends
- **Specialized filters**: notch, comb, allpass, peaking EQ
- **Savitzky-Golay filter**: polynomial smoothing with arbitrary derivative order
- **Filter analysis**: gain, phase and stability (`analyze_filter`), group delay
- **Filter transformations**: lowpass to highpass, bandpass and bandstop, bilinear transform

### Convolution & Correlation
- 1-D convolution with `full`, `same`, `valid` modes and `direct`, `fft`, `auto` methods
- Cross-correlation and autocorrelation
- Basic deconvolution (Wiener)
- FFT-based fast convolution via OxiFFT

### Spectral Analysis
- Periodogram (rectangular window)
- Welch's method for power spectral density (PSD) estimation
- Short-time Fourier transform (STFT) and inverse STFT
- Spectrogram with configurable window, overlap, and FFT size
- Lomb-Scargle periodogram for unevenly sampled data
- **Multitaper spectral estimation** (DPSS / Slepian sequences): minimises spectral leakage; adaptive weighting
- **Parametric spectral estimation**:
  - AR model (Yule-Walker, Burg, Covariance, Modified Covariance)
  - ARMA model spectral estimation
  - MUSIC (MUltiple SIgnal Classification) for superresolution frequency estimation
  - ESPRIT (Estimation of Signal Parameters via Rotational Invariance Techniques)
- Coherence and cross-power spectral density
- Signal detrending (constant, linear, polynomial)

### Time-Frequency Representations
- **Synchrosqueezing transform (SST)**: time-frequency reassignment for sharp IF ridges; ridge extraction
- **Reassigned spectrogram**: locally improved time-frequency localisation via phase derivatives
- **Wigner-Ville distribution (WVD)** and Pseudo-WVD (PWVD)
- Cohen's class of time-frequency distributions (Choi-Williams, Born-Jordan)
- Zoom FFT (chirp-z transform) for high-resolution analysis in a sub-band
- Hilbert transform and analytic signal, instantaneous frequency and amplitude

### Wavelet Transforms
- Discrete Wavelet Transform (DWT): Haar, Daubechies (2–20), Symlets, Coiflets, Biorthogonal
- Continuous Wavelet Transform (CWT): Morlet, Paul, DOG, Mexican Hat
- Stationary / undecimated DWT (SWT) for shift-invariant decomposition
- Dual-tree complex wavelet transform (DTCWT)
- Wavelet packets (full binary tree decomposition)
- **Wavelet denoising**: VisuShrink, BayesShrink, SUREshrink threshold selection; hard and soft thresholding

### Empirical Mode Decomposition & HHT
- **EMD (Empirical Mode Decomposition)**: intrinsic mode function (IMF) extraction via sifting algorithm; stopping criterion (Cauchy, fixed iterations, S-number)
- **EEMD** (Ensemble EMD) for mode mixing reduction
- **Hilbert-Huang Transform (HHT)**: instantaneous frequency and amplitude of each IMF
- **HHT spectrum** (Hilbert spectrum) for time-frequency-energy representation

### Adaptive Filters
- **LMS (Least Mean Squares)**: normalized LMS (NLMS), variable step size, frequency-domain and set-membership variants
- **RLS (Recursive Least Squares)**: standard RLS with a forgetting factor
- **Kalman adaptive filter**: state-space formulation for tracking non-stationary signals
- Applications: echo cancellation, noise cancellation, channel equalization, system identification

### State Estimation (Kalman Family)
- **Kalman filter** (`kalman::KalmanFilter`) and Rauch-Tung-Striebel (RTS) smoother (`kalman::legacy`)
- **Extended Kalman Filter (EKF)**: linearisation via Jacobians, analytical or numerical (`kalman::extended`)
- **Unscented Kalman Filter (UKF)**: sigma-point propagation (`kalman::unscented`)
- **Ensemble Kalman Filter (EnKF)**: Monte Carlo ensemble propagation for high-dimensional state (`kalman::ensemble`)
- **Information Filter**: dual/information-form linear Kalman filter (`kalman::information`)
- **Particle filter**: sequential Monte Carlo for nonlinear/non-Gaussian systems, with Gaussian and Student-t likelihoods and configurable resampling (`kalman::particle`)

### Compressed Sensing & Sparse Recovery
- **OMP (Orthogonal Matching Pursuit)**: greedy sparse recovery with sparsity or residual stopping
- **Basis Pursuit / LASSO**: L1-minimisation via ADMM and ISTA/FISTA
- **ISTA / FISTA** (Iterative Soft Thresholding): convergence-guaranteed sparse recovery
- **CoSaMP** (Compressive Sampling Matching Pursuit)
- Measurement matrix construction: Gaussian, Bernoulli, subsampled DFT
- Signal recovery from compressive measurements with noise

### Independent Component Analysis (ICA) & Blind Source Separation (BSS)
- **FastICA**: fixed-point algorithm with logcosh and kurtosis contrast functions
- **JADE (Joint Approximate Diagonalisation of Eigenmatrices)**: fourth-order cumulant-based ICA
- **SOBI (Second Order Blind Identification)**: based on non-stationarity and temporal structure
- **Convolutive BSS**: frequency-domain approach for reverberant mixtures
- **NMF audio source separation**: non-negative matrix factorisation with Itakura-Saito divergence (for magnitude spectrograms)

### Cepstral Analysis & MFCCs
- Complex and real cepstrum computation and inverse cepstrum
- Liftering (quefrency-domain windowing)
- **MFCC (Mel-Frequency Cepstral Coefficients)**:
  - Mel filterbank design
  - Log mel spectrogram
  - DCT for coefficient extraction
  - Delta and delta-delta (velocity and acceleration) coefficients
- Pitch (F0) estimation: cepstral method (`cepstral_pitch_detect`)

### System Identification
- **ARX** (Autoregressive with Exogenous input): least-squares estimation, order selection
- **ARMAX**: iterative least-squares for MA noise modelling
- **N4SID** (Numerical Algorithms for Subspace State Space System Identification): subspace-based state-space identification
- **Eigensystem Realisation Algorithm (ERA)**: impulse-response-based realisation
- Transfer function and state-space model estimation
- Validation: residual analysis, one-step-ahead prediction, cross-validation

### Matched Filter & Detection
- **Matched filter**: correlate received signal with known template; SNR-optimal detection
- **CFAR (Constant False Alarm Rate)** detector:
  - Cell-Averaging CFAR (CA-CFAR)
  - Order Statistics CFAR (OS-CFAR)
  - Greatest Of / Smallest Of CFAR (GO/SO-CFAR)
- **Pulse compression**: linear frequency modulation (LFM/chirp)
- Radar range-Doppler processing (2D FFT with Doppler windowing)

### Resampling
- Upsampling, downsampling, and arbitrary rational resampling
- Polyphase filterbank-based efficient resampling
- Anti-aliasing filter design for downsampling

### Waveform Generation
- Square (duty cycle), sawtooth
- Chirp (linear, quadratic, logarithmic, hyperbolic frequency sweep)
- Gaussian pulse and Gaussian modulated sinusoid
- Maximum length and pseudo-random binary sequences, Golomb rulers
- Noise: pink (1/f), brown (1/f²)

### Linear System Analysis
- Transfer function and state-space representation
- Frequency response (`bode`), pole-zero maps, root locus
- Step response, impulse response, response to any input (`lsim`)
- Stability analysis: poles, Nyquist diagram, gain/phase margins
- System interconnection: series, parallel, feedback loops
- Continuous-to-discrete conversion (zero-order hold)

### Signal Measurements
- RMS, peak-to-peak, peak-to-RMS ratio, SNR, THD, SINAD, ENOB

### Music Information Retrieval (MIR)
- Chroma features: CQT-based chroma (`cqt::chromagram`)
- Onset detection: spectral flux (`streaming::spectral_analysis::SpectralFlux`)
- **Not currently implemented** (the crate's only implementation, `mir.rs`, was removed with no
  replacement wired during v0.6.5's dead-code cleanup — see "What's New" above): beat tracking and
  tempo estimation, PCP chroma, HFC/complex-domain onset detection, tonal centroid (Harmonic
  Network), key detection, and structural segmentation via self-similarity matrices

### Radar Signal Processing
- Linear and non-linear frequency-modulated chirp waveforms
- Pulse Doppler processing: coherent integration, range-Doppler maps
- CFAR detection in range-Doppler domain
- Sidelobe suppression (weighting windows in range and Doppler)

### Denoising

- Wiener filter, total variation, non-local means and median filters for 1-D signals
- Wavelet thresholding (hard, soft, garrote)

---

## Quick Start

```toml
[dependencies]
scirs2-signal = "0.6.8"
```

### Butterworth Low-Pass Filter

```rust
use scirs2_signal::filter::{butter, filtfilt, FilterType};
use std::f64::consts::PI;

let fs = 1000.0_f64;
// 5 Hz and 150 Hz
let signal: Vec<f64> = (0..1000)
    .map(|i| i as f64 / fs)
    .map(|t| (2.0 * PI * 5.0 * t).sin() + 0.3 * (2.0 * PI * 150.0 * t).sin())
    .collect();

// 4th order, 20 Hz; the frequency is relative to half of the sampling rate
let (b, a) = butter(4, 20.0 / (fs / 2.0), FilterType::Lowpass)?;

// forward and backward: no delay
let filtered = filtfilt(&b, &a, &signal)?;
assert!((filtered[550] - (2.0 * PI * 5.0 * 0.55).sin()).abs() < 1e-3);
```

### STFT and Spectrogram

```rust
use scirs2_signal::spectral::{spectrogram, stft};

let fs = 8000.0_f64;
let signal: Vec<f64> = (0..8000).map(|i| (0.3 * i as f64).sin()).collect();

let (freqs, times, values) =
    stft(&signal, Some(fs), Some("hann"), Some(256), None, None, None, None, None)?;
println!("STFT: {} frequencies, {} frames", freqs.len(), times.len());
assert_eq!(values.len(), freqs.len());

let (freqs, _, power) =
    spectrogram(&signal, Some(fs), Some("hamming"), Some(512), None, None, None, None, None)?;
assert_eq!(power.len(), freqs.len());
```

### MFCC Extraction

```rust
use scirs2_signal::cepstral::{mfcc_extract, MfccConfig};

// 1 second of audio at 16 kHz
let audio: Vec<f64> = (0..16000).map(|i| (0.2 * i as f64).sin()).collect();

let config = MfccConfig { n_mfcc: 13, ..MfccConfig::new(16000.0) };
// Frames of 25 ms every 10 ms
let features = mfcc_extract(&audio, &config, 400, 160)?;
println!("{} frames", features.len());
```

### OMP Sparse Recovery

```rust
use scirs2_core::ndarray::{Array1, Array2};
use scirs2_signal::compressed_sensing::{omp, OmpConfig};

// 16 measurements y = phi x of a vector of length 32 with two non-zero elements
let phi = Array2::from_shape_fn((16, 32), |(i, j)| (((i + 1) * (j + 1) * (i + j + 3)) as f64).sin());
let mut x = Array1::<f64>::zeros(32);
x[3] = 1.0;
x[20] = -2.0;
let y = phi.dot(&x);

let config = OmpConfig { sparsity: 2, ..Default::default() };
let recovered = omp(&phi, &y, &config)?;
println!("x[3] = {:.3}, x[20] = {:.3}", recovered[3], recovered[20]);
```

### Kalman Filter Tracking

```rust
use scirs2_signal::kalman::KalmanFilter;

// Constant-velocity 1D model: state = [position, velocity]
let mut kf = KalmanFilter::new(2, 1); // (state_dim, obs_dim)
kf.set_F(vec![vec![1.0, 1.0], vec![0.0, 1.0]])?;
kf.set_H(vec![vec![1.0, 0.0]])?;
kf.set_Q(vec![vec![0.01, 0.0], vec![0.0, 0.01]])?;
kf.set_R(vec![vec![0.1]])?;
kf.set_initial_state(&[0.0, 1.0])?;

for observation in [1.1, 1.9, 3.2, 4.0] {
    kf.predict()?;
    kf.update(&[observation])?;
    println!("Position estimate: {:.3}", kf.state()[0]);
}
```

### Matched Filter Detection

```rust
use scirs2_signal::radar::{cfar_detector, matched_filter, CfarConfig, CfarVariant};

// An echo of the template that begins at sample 120, in weak noise
let template = [1.0, 1.0, 1.0, -1.0, 1.0];
let mut received: Vec<f64> = (0..256).map(|i| 0.05 * (i as f64 * 2.3).sin()).collect();
for (sample, value) in received[120..].iter_mut().zip(template) {
    *sample += value;
}
let filtered = matched_filter(&received, &template)?;

// CA-CFAR detection: 16 reference cells, 4 guard cells, Pfa = 1e-4
let power: Vec<f64> = filtered.iter().map(|v| v * v).collect();
let config = CfarConfig::new(16, 4, 1e-4, CfarVariant::CellAveraging)?;
println!("Detections: {:?}", cfar_detector(&power, &config)?);
```

### AR Spectral Estimation

```rust
use scirs2_core::ndarray::Array1;
use scirs2_signal::parametric::{ar_spectrum, burg_method};

let signal: Array1<f64> = (0..1024).map(|i| (0.8 * i as f64).sin() + 0.1 * (i as f64 * i as f64).cos()).collect();

// Fit AR(16) with Burg's method
let (ar_coeffs, _, variance) = burg_method(&signal, 16)?;

// The spectrum at 512 frequencies up to half of the sampling rate 1
let freqs = Array1::linspace(0.0, 0.5, 512);
let psd = ar_spectrum(&ar_coeffs, variance, &freqs, 1.0)?;
```

---

## API Overview

| Module | Description |
|---|---|
| `filter` | IIR/FIR design, filtfilt, notch, comb |
| `filter::iir` | Butterworth, Chebyshev, Elliptic, Bessel prototypes |
| `filter::application` | `lfilter`, `filtfilt`, `minimum_phase`, `group_delay` |
| `spectral` | Periodogram, Welch, STFT, spectrogram, Lomb-Scargle |
| `time_frequency` | Wigner-Ville/Pseudo-WVD, Cohen's class (Choi-Williams, Born-Jordan), reassigned spectrogram — the standalone `wvd`/`reassigned`/`reassignment` modules were deleted as duplicates in v0.6.5; this already-wired module is the surviving implementation |
| `synchrosqueezing` | SST, ridge extraction, inverse SST |
| `czt` | Chirp-Z transform, Zoom FFT, Goertzel, Sliding DFT — merged in from the former `zoom_fft` module (renamed in v0.6.5) |
| `cepstral` | Complex/real cepstrum, MFCC, mel filterbank, pitch estimation, inverse cepstrum, liftering — merged in from the former `cepstrum` module (renamed in v0.6.5) |
| `kalman` | Standard/EKF/UKF/ensemble/information/particle Kalman filters, RTS smoother — newly wired in v0.6.5, previously present as unreachable source only |
| `adaptive` | LMS, NLMS, RLS (module renamed from `adaptive_filter`) |
| `compressed_sensing` | OMP, CoSaMP, ISTA/FISTA, basis pursuit, LASSO, measurement matrices — newly wired in v0.6.5; the duplicate `compressive_sensing`/`sparse_recovery`/`source_separation` modules were deleted |
| `bss` | FastICA, JADE, SOBI, convolutive BSS, NMF audio — newly wired in v0.6.5, previously present as unreachable source only |
| `sysid_enhanced` | ARX, ARMAX, N4SID, ERA, validation |
| `emd` | EMD, EEMD, Hilbert-Huang spectrum (`hilbert_huang_spectrum`) |
| `multiscale` | HHT (wraps `emd`'s EMD/EEMD with the Hilbert transform) and Variational Mode Decomposition (VMD) |
| `radar` | Matched filter, CA/OS/GO/SO-CFAR, pulse compression — newly wired in v0.6.5, previously present as unreachable source only |
| `cqt` | Constant-Q transform; CQT-based chromagram (`chromagram`) — the only MIR-adjacent feature still wired after v0.6.5's `mir.rs` cleanup |
| `parametric` | AR (Yule-Walker, Burg, covariance), ARMA |
| `multitaper` | Multitaper spectra (DPSS), coherence |
| `dwt` / `swt` / `wpt` / `wavelets` | Discrete, stationary and packet transforms; continuous wavelets |
| `denoise` | Wavelet thresholds: universal, SURE, minimax |
| `lti` | Transfer function, state-space, Bode, root locus |
| `waveforms` | Chirp, sweeps, square, sawtooth, Gaussian pulse, noise |
| `convolve` | 1-D convolution and correlation with mode control |
| `resampling` | Upsampling, downsampling, polyphase rational resampling |
| `spectral_scipy_validation_v2` | Comparison of spectra with stored values |

---

## Feature Flags

| Flag | Description |
|---|---|
| `parallel` | Rayon parallel computation (`scirs2-core/parallel`) — in `default` |
| `unstable_avx512` | Experimental AVX-512 support |

Corrected 2026-07-15: `default = ["parallel"]` (not "none" as previously stated). SIMD acceleration (via `scirs2-core`'s `simd` feature) and Serde support are unconditional dependencies of this crate — always compiled in, not optional feature flags that can be toggled off. Pure Rust throughout, no C/Fortran dependencies.

---

## Links

- [SciRS2 project](https://github.com/cool-japan/scirs)
- [docs.rs](https://docs.rs/scirs2-signal)
- [crates.io](https://crates.io/crates/scirs2-signal)
- [TODO.md](./TODO.md)

## License

Apache License 2.0. See [LICENSE](../LICENSE) for details.
