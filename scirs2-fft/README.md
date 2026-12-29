# scirs2-fft

[![crates.io](https://img.shields.io/crates/v/scirs2-fft)](https://crates.io/crates/scirs2-fft)
[![License](https://img.shields.io/badge/license-Apache--2.0-blue.svg)](../LICENSE)
[![Documentation](https://img.shields.io/docsrs/scirs2-fft)](https://docs.rs/scirs2-fft)
[![Status](https://img.shields.io/badge/status-stable-brightgreen)]()

**Fast Fourier Transform library for Rust, modeled after SciPy's fft module.**

`scirs2-fft` provides a comprehensive suite of frequency-domain algorithms — FFT, RFFT, DCT/DST, STFT, NUFFT, sparse FFT, fractional FFT, wavelet packets, the Hilbert-Huang transform, and more — all in pure Rust using OxiFFT as the core FFT engine.

**0.6.8:** `fft(x, None)` and `ifft(x, None)` return as many values as `x` has; they padded `x` with zeros to the next power of two. The same holds for `fft_simd`, `ifft_simd`, `fft_adaptive` and `ifft_adaptive`. Code that wants the padding passes `Some(x.len().next_power_of_two())`. `dct` and `idct` agree with SciPy for `"ortho"` and invert each other for all four types, and `fftfreq` is right for every spacing. Known issues: `fht`, `frft`, `hfft` of half a signal, `rfft2` with a norm, `dst` type 3 with `"ortho"`. See CHANGELOG.md `[0.6.8]`.

## Installation

```toml
[dependencies]
scirs2-fft = "0.6.8"
```

With parallel processing:

```toml
[dependencies]
scirs2-fft = { version = "0.6.8", features = ["parallel"] }
```

## Features (v0.6.8)

### Core Transforms

| Function | SciPy Equivalent | Description |
|----------|-----------------|-------------|
| `fft` / `ifft` | `scipy.fft.fft` | Complex-to-complex 1D FFT |
| `rfft` / `irfft` | `scipy.fft.rfft` | Real-input optimized FFT |
| `fft2` / `ifft2` | `scipy.fft.fft2` | 2D FFT |
| `fftn` / `ifftn` | `scipy.fft.fftn` | N-dimensional FFT |
| `rfft2` / `irfft2` | `scipy.fft.rfft2` | 2D real FFT |
| `rfftn` / `irfftn` | `scipy.fft.rfftn` | N-dimensional real FFT |
| `fftfreq` / `rfftfreq` | `scipy.fft.fftfreq` | Sample frequency computation |
| `fftshift` / `ifftshift` | `scipy.fft.fftshift` | Zero-frequency centering |
| `next_fast_len` | `scipy.fft.next_fast_len` | Optimal FFT size selection |

### DCT and DST Variants

- DCT and DST types I to IV with their inverses, in one, two and N dimensions (`DCTType`, `DSTType`)
- Types V to VIII as functions of their own (`dct_v` … `dct_viii`, `dst_v` … `dst_viii`)
- MDCT and MDST (`mdct`, `imdct`, `mdst`, `imdst`)

### Window Functions Library

`Window` (`get_window`):
- Rectangular, Hann, Hamming, Blackman, Bartlett, flat top
- Kaiser, Gaussian, Tukey, Parzen, Bohman, Bartlett-Hann, cosine, exponential
- Blackman-Harris, Nuttall

`ExtendedWindow` (`get_extended_window`):
- Dolph-Chebyshev, Slepian (DPSS), Taylor, Lanczos, Planck taper, Poisson, Hann-Poisson, Cauchy, ultraspherical

### Short-Time Fourier Transform

- `spectrogram_stft` / `istft` with configurable window, overlap, and boundary handling
- `spectrogram` (power spectral density)
- Normalized spectrogram for visualization
- Waterfall plot data generation (3D mesh, line stacks)
- Coherence (`spectral_coherence`), reassigned spectrogram, synchrosqueezing, Griffin-Lim

### Sparse FFT

- Sublinear sparse FFT (O(k log n) for k-sparse signals)
- Compressed sensing-based sparse FFT
- Iterative sparse FFT (robust to noise)
- Frequency pruning variant
- Spectral flatness variant
- Batch sparse FFT (parallel CPU processing)
- GPU-accelerated sparse FFT (CUDA/ROCm/SYCL via feature flag)

### Specialized Transforms

- Fractional Fourier Transform (FrFT) — 3 algorithm variants (chirp decomposition, Ozaktas, eigenvectors of the DFT)
- Chirp-Z Transform (CZT) — FFT on arbitrary contours in the z-plane
- Non-Uniform FFT (NUFFT) types 1 and 2 (`nufft_type1`, `nufft_type2`)
- Fast Hankel Transform (FHT)
- Hilbert transform (analytic signal)
- Hartley transform
- Bluestein's algorithm for prime-length FFT
- Mixed-radix FFT (arbitrary composite lengths)

### Spectral Estimation

- `spectrogram` with density and spectrum scaling
- Coherence of two signals (`spectral_coherence`)
- Ambiguity function, cyclostationary analysis, Wigner-Ville distribution (`ambiguity`, `cyclostationary`, `wigner_ville`)

The Lomb-Scargle periodogram, Welch's method, multitaper and parametric spectral estimation are in
[`scirs2-signal`](https://crates.io/crates/scirs2-signal).

### Wavelet Packets

- Wavelet packet transform tree
- Best-basis selection (entropy criterion)
- Reconstruction from wavelet packet tree
- Wavelets: Haar, Daubechies 2 to 5, Symlets 2 and 4, Coiflet 1, biorthogonal 2.2

### Hilbert-Huang Transform (HHT)

- Empirical Mode Decomposition (EMD) into Intrinsic Mode Functions (IMFs)
- Instantaneous frequency and amplitude via Hilbert transform
- Ensemble EMD (`eemd`) for noise-assisted decomposition
- Hilbert spectrum visualization data

### Multidimensional FFT Utilities

- Row-column decomposition for 2D FFT
- Separable N-dimensional FFT plans
- Mixed-radix N-dimensional FFT
- In-place 2D FFT with memory-efficient tiling

### Convolution and Correlation

- Convolution, cross-correlation and FIR filters by FFT (`convolve`, `cross_correlate`, `fir_filter`)

`convolve` uses only the first 512 samples of each input, and `frequency_filter` only the first 1024
samples of the signal. For longer signals use `scirs2-signal`.

### Plan Caching and Execution

- Automatic plan reuse for repeated same-size transforms (thread-safe cache)
- Parallel planner: create multiple plans concurrently
- Parallel executor: execute batch FFTs across worker threads
- Memory-efficient streaming FFT for large arrays

## Usage Examples

### Basic 1D FFT

```rust
use scirs2_fft::{fft, ifft, rfft};

let signal = vec![1.0_f64, 2.0, 3.0, 4.0, 3.0, 2.0, 1.0, 0.0];

// Complex FFT
let spectrum = fft(&signal, None)?;

// Inverse FFT
let recovered = ifft(&spectrum, None)?;

// Real FFT (more efficient for real inputs)
let real_spectrum = rfft(&signal, None)?;  // length = n/2 + 1
```

### DCT

```rust
use scirs2_fft::{dct, idct, DCTType};

let data = vec![1.0_f64, 2.0, 3.0, 4.0];
let coeffs = dct(&data, Some(DCTType::Type2), Some("ortho"))?;   // DCT-II (most common)
let back = idct(&coeffs, Some(DCTType::Type2), Some("ortho"))?;
```

### STFT and Spectrogram

```rust
use scirs2_fft::{spectrogram, spectrogram_stft, Window};

let fs = 44100.0_f64;
let signal: Vec<f64> = (0..44100).map(|i| (2.0 * std::f64::consts::PI * 440.0 * i as f64 / fs).sin()).collect();

// Short-Time Fourier Transform
let (freqs, times, stft_mat) = spectrogram_stft(&signal, Window::Hann, 1024, Some(512), None, Some(fs), None, None, None)?;

// Power spectral density spectrogram
let (freqs, times, psd) = spectrogram(&signal, Some(fs), Some(Window::Hann), Some(1024), Some(512), None, None, Some("density"), Some("psd"))?;
```

### Fractional Fourier Transform

```rust
use scirs2_fft::frft;

let signal: Vec<f64> = (0..256).map(|i| (0.1 * i as f64).sin()).collect();
// alpha = 0.5: halfway between time and frequency domain
let result = frft(&signal, 0.5, None)?;
```

### Sparse FFT

```rust
use scirs2_fft::sparse_fft::{sparse_fft, SparseFFTAlgorithm};

let signal: Vec<f64> = (0..256)
    .map(|i| (2.0 * std::f64::consts::PI * 10.0 * i as f64 / 256.0).sin())
    .collect();

// Signal with only a few significant frequency components
let result = sparse_fft(&signal, 2, Some(SparseFFTAlgorithm::Sublinear), None)?;
println!("Dominant frequencies: {:?}", result.indices);
println!("Their amplitudes: {:?}", result.values);
```

### Wavelet Packet Transform

```rust
use scirs2_fft::{wp_best_basis, wp_reconstruct, wpd, WaveletPacket};

let signal: Vec<f64> = (0..256).map(|i| (i as f64 * 0.1).sin()).collect();
let tree = wpd(&signal, WaveletPacket::Db4, 4)?;
let energy_entropy = |c: &[f64]| -c.iter().map(|x| x * x).filter(|e| *e > 0.0).map(|e| e * e.ln()).sum::<f64>();
let basis = wp_best_basis(&tree, energy_entropy)?;
let restored = wp_reconstruct(&tree, &basis)?;
```

## Feature Flags

| Feature | Description |
|---------|-------------|
| `parallel` | Multi-threaded FFT execution and batch processing via Rayon (in `default`) |
| `simd` | SIMD-accelerated butterfly operations and window application |
| `serde` | Serialization support |
| `wgpu` | wgpu-based GPU FFT dispatch (`fft_auto_dispatch`/`fft_batch_gpu`/`overlap_save_gpu`; auto-routes to GPU above a size threshold, falls back to CPU cleanly when no adapter is found) |
| `cuda` | Optional pure-Rust CUDA FFT backend (via `oxicuda-*`), NVIDIA-only, runtime-probed |
| `hip` | AMD ROCm/HIP sparse FFT backend |
| `sycl` | Cross-platform SYCL sparse FFT backend |
| `python` | Python bindings (via `scirs2-core/python`) |

There is no feature `gpu`. `default = ["helper", "window", "parallel", "oxifft"]`; `helper`, `window`, `minimal`, `oxifft` and `never` are internal.

## Links

- [API Documentation](https://docs.rs/scirs2-fft)
- [SciRS2 Repository](https://github.com/cool-japan/scirs)

## License

Licensed under the Apache License 2.0. See [LICENSE](../LICENSE) for details.
