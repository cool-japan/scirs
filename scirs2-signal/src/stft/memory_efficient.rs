//! Memory-efficient STFT processing for large signals
//!
//! This module provides memory-optimized STFT computation that can handle
//! very large signals by processing them in chunks.

use super::core::ShortTimeFft;
use super::types::*;
use crate::error::{SignalError, SignalResult};
use scirs2_core::ndarray::{s, Array2};
use scirs2_core::numeric::Complex64;
use scirs2_core::numeric::{Float, NumCast};
use std::fmt::Debug;

/// Memory-efficient STFT processor for large signals
pub struct MemoryEfficientStft {
    stft: ShortTimeFft,
    config: MemoryEfficientStftConfig,
}

impl MemoryEfficientStft {
    /// Create a new memory-efficient STFT processor
    pub fn new(
        window: &[f64],
        hop_size: usize,
        fs: f64,
        stft_config: Option<StftConfig>,
        memory_config: MemoryEfficientStftConfig,
    ) -> SignalResult<Self> {
        let stft = ShortTimeFft::new(window, hop_size, fs, stft_config)?;

        Ok(Self {
            stft,
            config: memory_config,
        })
    }

    /// Calculate optimal chunk size based on memory constraints
    fn calculate_chunk_size(&self, signal_length: usize) -> usize {
        if let Some(chunk_size) = self.config.chunk_size {
            return chunk_size;
        }

        // Estimate memory usage per sample
        let window_length = self.stft.win.len();
        let fft_size = self.stft.mfft;
        let hop_size = self.stft.hop;

        // Estimate frames per MB
        let frames_per_mb = if self.config.magnitude_only {
            // Only storing magnitude: 8 bytes per complex sample -> 8 bytes per magnitude
            1_000_000 / (fft_size * 8)
        } else {
            // Storing complex values: 16 bytes per complex sample
            1_000_000 / (fft_size * 16)
        };

        let max_frames = frames_per_mb * self.config.memory_limit;
        let samples_per_chunk = max_frames * hop_size + window_length;

        // Ensure chunk size is reasonable
        samples_per_chunk.min(signal_length).max(window_length * 2)
    }

    /// Ranges of slices, each with about the samples of one chunk
    fn chunks(&self, length: usize) -> Vec<std::ops::Range<isize>> {
        let window = self.stft.win.len();
        let samples = self.calculate_chunk_size(length).saturating_sub(window);
        let step = (samples / self.stft.hop).max(1);
        let end = self.stft.p_max(length);
        (self.stft.p_min()..end)
            .step_by(step)
            .map(|first| first..(first + step as isize).min(end))
            .collect()
    }

    fn converted<T: Float + NumCast + Debug>(signal: &[T]) -> SignalResult<Vec<f64>> {
        if signal.is_empty() {
            return Err(SignalError::ValueError("Input signal is empty".to_string()));
        }
        let number = |x: &T| {
            NumCast::from(*x)
                .ok_or_else(|| SignalError::ValueError(format!("Could not convert {x:?} to f64")))
        };
        signal.iter().map(number).collect()
    }

    /// Process STFT in chunks for memory efficiency
    ///
    /// The result is the one of [`ShortTimeFft::stft`].
    pub fn stft_chunked<T>(&self, signal: &[T]) -> SignalResult<Array2<Complex64>>
    where
        T: Float + NumCast + Debug + Send + Sync,
    {
        let x = Self::converted(signal)?;
        let count = self.stft.p_num(x.len());
        let mut result = Array2::zeros((self.stft.f_pts(), count));
        let first = self.stft.p_min();
        for slices in self.chunks(x.len()) {
            let places = s![.., slices.start - first..slices.end - first];
            result
                .slice_mut(places)
                .assign(&self.stft.frames(&x, slices)?);
        }
        Ok(result)
    }

    /// Process spectrogram in chunks (magnitude only for memory efficiency)
    pub fn spectrogram_chunked<T>(&self, signal: &[T]) -> SignalResult<Array2<f64>>
    where
        T: Float + NumCast + Debug + Send + Sync,
    {
        let x = Self::converted(signal)?;
        let count = self.stft.p_num(x.len());
        let mut result = Array2::zeros((self.stft.f_pts(), count));
        let first = self.stft.p_min();
        for slices in self.chunks(x.len()) {
            let places = s![.., slices.start - first..slices.end - first];
            let part = self.stft.frames(&x, slices)?;
            result
                .slice_mut(places)
                .assign(&part.mapv(|z| z.norm_sqr()));
        }
        Ok(result)
    }

    /// Estimate memory usage for processing a signal of given length
    pub fn memory_estimate(&self, signal_length: usize) -> f64 {
        let window_length = self.stft.win.len();
        let fft_size = self.stft.mfft;
        let hop_size = self.stft.hop;

        // Estimate number of frames
        let frames = (signal_length + hop_size - 1) / hop_size;

        // Memory for STFT matrix
        let stft_memory = if self.config.magnitude_only {
            frames * fft_size * 8 // 8 bytes per f64
        } else {
            frames * fft_size * 16 // 16 bytes per Complex64
        };

        // Memory for chunking buffers
        let chunk_size = self.calculate_chunk_size(signal_length);
        let chunk_memory = chunk_size * 8; // Signal buffer

        (stft_memory + chunk_memory) as f64 / 1_000_000.0 // Convert to MB
    }

    /// Automatically choose processing method based on signal size and memory
    pub fn stft_auto<T>(&self, signal: &[T]) -> SignalResult<Array2<Complex64>>
    where
        T: Float + NumCast + Debug + Send + Sync,
    {
        let estimated_memory = self.memory_estimate(signal.len());

        if estimated_memory <= self.config.memory_limit as f64 {
            // Can fit in memory, use regular STFT
            self.stft.stft(signal)
        } else {
            // Too large, use chunked processing
            self.stft_chunked(signal)
        }
    }

    /// Automatically choose spectrogram processing method
    pub fn spectrogram_auto<T>(&self, signal: &[T]) -> SignalResult<Array2<f64>>
    where
        T: Float + NumCast + Debug + Send + Sync,
    {
        let estimated_memory = self.memory_estimate(signal.len());

        if estimated_memory <= self.config.memory_limit as f64 {
            // Can fit in memory, use regular spectrogram
            self.stft.spectrogram(signal)
        } else {
            // Too large, use chunked processing
            self.spectrogram_chunked(signal)
        }
    }

    /// Process STFT with parallel chunking
    pub fn stft_parallel_chunked<T>(&self, signal: &[T]) -> SignalResult<Array2<Complex64>>
    where
        T: Float + NumCast + Debug + Send + Sync,
    {
        if !self.config.parallel {
            return self.stft_chunked(signal);
        }
        use scirs2_core::parallel_ops::parallel_map;

        let x = Self::converted(signal)?;
        let chunks = self.chunks(x.len());
        let parts = parallel_map(&chunks, |slices| self.stft.frames(&x, slices.clone()));
        let mut result = Array2::zeros((self.stft.f_pts(), self.stft.p_num(x.len())));
        let first = self.stft.p_min();
        for (slices, part) in chunks.iter().zip(parts) {
            let places = s![.., slices.start - first..slices.end - first];
            result.slice_mut(places).assign(&part?);
        }
        Ok(result)
    }

    /// Get memory usage information
    pub fn memory_info(&self, signal_length: usize) -> MemoryInfo {
        let estimated_memory = self.memory_estimate(signal_length);
        let chunk_size = self.calculate_chunk_size(signal_length);
        let num_chunks = (signal_length + chunk_size - 1) / chunk_size;

        MemoryInfo {
            estimated_memory_mb: estimated_memory,
            chunk_size,
            num_chunks,
            memory_limit_mb: self.config.memory_limit,
            will_use_chunking: estimated_memory > self.config.memory_limit as f64,
        }
    }
}

impl Default for MemoryEfficientStftConfig {
    fn default() -> Self {
        Self {
            memory_limit: 512, // 512 MB default
            chunk_size: None,
            chunk_overlap: 0,
            magnitude_only: false,
            parallel: false,
        }
    }
}

/// Memory usage information for STFT processing
#[derive(Debug, Clone)]
pub struct MemoryInfo {
    /// Estimated memory usage in MB
    pub estimated_memory_mb: f64,
    /// Chunk size that will be used
    pub chunk_size: usize,
    /// Number of chunks for processing
    pub num_chunks: usize,
    /// Memory limit in MB
    pub memory_limit_mb: usize,
    /// Whether chunking will be used
    pub will_use_chunking: bool,
}
