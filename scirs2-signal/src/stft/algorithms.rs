//! STFT algorithms implementation
//!
//! This module contains the forward and inverse STFT algorithms,
//! including FFT operations and frame processing.

use super::core::ShortTimeFft;
use super::types::*;
use crate::error::{SignalError, SignalResult};
use scirs2_core::ndarray::{Array1, Array2};
use scirs2_core::numeric::Complex64;
use scirs2_core::numeric::{Float, NumCast};
use std::fmt::Debug;

use scirs2_fft::{fft as fft_compute, ifft as ifft_compute};

impl ShortTimeFft {
    /// Perform the Short-Time Fourier Transform
    ///
    /// # Arguments
    ///
    /// * `x` - Input signal
    ///
    /// # Returns
    ///
    /// * Complex-valued STFT matrix
    pub fn stft<T>(&self, x: &[T]) -> SignalResult<Array2<Complex64>>
    where
        T: Float + NumCast + Debug,
    {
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
            .collect::<SignalResult<Vec<_>>>()?;

        self.frames(&x_f64, self.p_min()..self.p_max(x.len()))
    }

    /// The slices with the given numbers; the signal is 0 outside
    pub(super) fn frames(
        &self,
        x: &[f64],
        slices: std::ops::Range<isize>,
    ) -> SignalResult<Array2<Complex64>> {
        let count = (slices.end - slices.start).max(0) as usize;
        let mut matrix = Array2::zeros((self.f_pts(), count));
        for (mut column, p) in matrix.columns_mut().into_iter().zip(slices) {
            let start = p * self.hop as isize - self.m_num_mid as isize;
            let mut frame = Array1::zeros(self.mfft);
            for (i, w) in self.win.iter().enumerate() {
                let place = start + i as isize;
                if place >= 0 && (place as usize) < x.len() {
                    frame[self.place_in_frame(i)] = x[place as usize] * w;
                }
            }
            column.assign(&self.fft(&frame)?);
        }
        Ok(matrix)
    }

    /// Place of a sample of the window in the frame that is transformed
    fn place_in_frame(&self, i: usize) -> usize {
        let shift = self.phase_shift.map_or(0, |shift| {
            (shift + self.m_num_mid as isize).rem_euclid(self.m_num as isize) as usize
        });
        (i + self.mfft - shift) % self.mfft
    }

    /// Factors of the frequencies `q` in the matrix
    fn factor(&self, q: usize) -> f64 {
        let scale = match self.scaling {
            ScalingMode::None => 1.0,
            ScalingMode::Magnitude => 1.0 / self.win.sum().abs(),
            ScalingMode::Psd => 1.0 / (self.fs * self.win.dot(&self.win)).sqrt(),
        };
        // The constant and the Nyquist frequency have no partner
        let alone = q == 0 || 2 * q == self.mfft;
        match (self.fft_mode, self.scaling) {
            (FftMode::OneSided2X, ScalingMode::Psd) if !alone => scale * 2.0_f64.sqrt(),
            (FftMode::OneSided2X, _) if !alone => scale * 2.0,
            _ => scale,
        }
    }

    /// Perform the inverse Short-Time Fourier Transform
    ///
    /// # Arguments
    ///
    /// * `X` - STFT matrix
    /// * `k0` - Start sample (default: [`Self::k_min`], which is negative or 0, the start of the first slice)
    /// * `k1` - End sample (default: the end of the last slice)
    ///
    /// # Returns
    ///
    /// * Reconstructed signal
    pub fn istft(
        &self,
        x: &Array2<Complex64>,
        k0: Option<usize>,
        k1: Option<usize>,
    ) -> SignalResult<Vec<f64>> {
        if x.is_empty() {
            return Err(SignalError::ValueError("STFT matrix is empty".to_string()));
        }

        let dual_window = self.synthesis_window()?;

        // Get dimensions
        let f_pts = x.shape()[0];
        let p_num = x.shape()[1];

        if f_pts != self.f_pts() {
            return Err(SignalError::ValueError(format!(
                "STFT matrix has {} frequency points, expected {}",
                f_pts,
                self.f_pts()
            )));
        }

        // Calculate signal boundaries
        let p_min = self.p_min();
        let k_min = self.k_min();
        let k_max = if let Some(k1_val) = k1 {
            k1_val as isize
        } else {
            // Equivalent to `self.k_max(n)` for the `n` that produced `p_num`
            // frames (i.e. `p_min + p_num == self.p_max(n)`), re-derived here
            // from `p_num` directly since `istft` is not given `n`: the last
            // included slice is `p_min + p_num - 1`, whose window ends at
            // `(p_min + p_num - 1) * hop - m_num_mid + m_num`.
            (p_min + p_num as isize - 1) * self.hop as isize - self.m_num_mid as isize
                + self.m_num as isize
        };

        let k0_val = k0.map(|k| k as isize).unwrap_or(k_min);

        if k0_val >= k_max {
            return Err(SignalError::ValueError(format!(
                "k0 ({}) must be less than k_max ({})",
                k0_val, k_max
            )));
        }

        // Initialize output signal
        let signal_len = (k_max - k0_val) as usize;
        let mut output = Array1::zeros(signal_len);

        // Process each frame
        for (p_idx, p) in (p_min..(p_min + p_num as isize)).enumerate() {
            // Inverse FFT for this frame
            let frame_spectrum = self.get_stft_frame(x, p_idx)?;
            let frame = self.ifft(&frame_spectrum)?;

            // Add to output with dual window
            let start = p * self.hop as isize - self.m_num_mid as isize - k0_val;

            for i in 0..self.m_num {
                let idx = start + i as isize;
                if idx >= 0 && (idx as usize) < signal_len {
                    let idx_u = idx as usize;
                    output[idx_u] += frame[self.place_in_frame(i)].re * dual_window[i];
                }
            }
        }

        Ok(output.to_vec())
    }

    /// Compute spectrogram (magnitude squared of STFT)
    pub fn spectrogram<T>(&self, x: &[T]) -> SignalResult<Array2<f64>>
    where
        T: Float + NumCast + Debug,
    {
        let stft_result = self.stft(x)?;
        Ok(stft_result.mapv(|c| c.norm_sqr()))
    }

    /// Get border points for visualization
    pub fn border_points(&self, n: usize) -> ((isize, isize), (isize, isize)) {
        let t_lo = self.p_min();
        let t_hi = self.p_max(n);
        let f_lo = self.k_min();
        let f_hi = self.k_max(n);
        ((t_lo, t_hi), (f_lo, f_hi))
    }

    // Helper methods for FFT operations

    /// Column of the matrix that belongs to a frame
    pub(super) fn fft(&self, frame: &Array1<f64>) -> SignalResult<Array1<Complex64>> {
        let n = frame.len();

        // Use scirs2_fft for O(n log n) FFT
        let frame_slice: Vec<f64> = frame.to_vec();
        let fft_vec = fft_compute(&frame_slice, Some(n))
            .map_err(|e| SignalError::ComputationError(format!("FFT computation failed: {e}")))?;
        let fft_result = Array1::from(fft_vec);

        Ok((0..self.f_pts())
            .map(|i| match self.fft_mode {
                FftMode::OneSided | FftMode::OneSided2X | FftMode::TwoSided => {
                    fft_result[i] * self.factor(i)
                }
                FftMode::Centered => fft_result[(i + n.div_ceil(2)) % n] * self.factor(0),
            })
            .collect())
    }

    /// Frame that belongs to a column of the matrix
    pub(super) fn ifft(&self, spectrum: &Array1<Complex64>) -> SignalResult<Array1<Complex64>> {
        let n = self.mfft;
        let mut full_spectrum = Array1::<Complex64>::zeros(n);
        for (i, value) in spectrum.iter().enumerate() {
            match self.fft_mode {
                FftMode::OneSided | FftMode::OneSided2X => {
                    let value = value / self.factor(i);
                    if i > 0 && 2 * i < n {
                        full_spectrum[n - i] = value.conj();
                    }
                    full_spectrum[i] = value;
                }
                FftMode::TwoSided => full_spectrum[i] = value / self.factor(i),
                FftMode::Centered => {
                    full_spectrum[(i + n.div_ceil(2)) % n] = value / self.factor(0);
                }
            }
        }

        // Apply inverse FFT using scirs2_fft for O(n log n) performance
        let full_spectrum_slice: Vec<Complex64> = full_spectrum.to_vec();
        let ifft_vec = ifft_compute(&full_spectrum_slice, Some(n))
            .map_err(|e| SignalError::ComputationError(format!("IFFT computation failed: {e}")))?;
        let result = Array1::from(ifft_vec);

        Ok(result)
    }

    /// Get a single frame from STFT matrix
    pub(super) fn get_stft_frame(
        &self,
        stft_matrix: &Array2<Complex64>,
        frame_idx: usize,
    ) -> SignalResult<Array1<Complex64>> {
        if frame_idx >= stft_matrix.shape()[1] {
            return Err(SignalError::ValueError(format!(
                "Frame index {} out of bounds for matrix with {} frames",
                frame_idx,
                stft_matrix.shape()[1]
            )));
        }

        let f_pts = stft_matrix.shape()[0];
        let mut frame = Array1::<Complex64>::zeros(f_pts);

        for i in 0..f_pts {
            frame[i] = stft_matrix[[i, frame_idx]];
        }

        Ok(frame)
    }
}
