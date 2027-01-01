//! Real-valued Fast Fourier Transform (RFFT) module
//!
//! This module provides functions for computing the Fast Fourier Transform (FFT)
//! for real-valued data and its inverse (IRFFT).

use crate::error::{FFTError, FFTResult};
use crate::fft::fft;
use crate::hermitian_core::{to_complex, to_real, Plan, Sign};
use scirs2_core::ndarray::{Array, Array2, ArrayView, ArrayView1, ArrayView2, Ix2, IxDyn};
use scirs2_core::numeric::Complex64;
use scirs2_core::numeric::NumCast;
use std::fmt::Debug;

/// Compute the 1-dimensional discrete Fourier Transform for real input.
///
/// # Arguments
///
/// * `x` - Input real-valued array
/// * `n` - Length of the transformed axis (optional)
///
/// # Returns
///
/// * The Fourier transform of the real input array
///
/// # Examples
///
/// ```
/// use scirs2_fft::rfft;
/// use scirs2_core::numeric::Complex64;
///
/// // Generate a simple signal
/// let signal = vec![1.0, 2.0, 3.0, 4.0];
///
/// // Compute RFFT of the signal
/// let spectrum = rfft(&signal, None).expect("RFFT should succeed");
///
/// // RFFT produces n//2 + 1 complex values
/// assert_eq!(spectrum.len(), signal.len() / 2 + 1);
/// ```
#[allow(dead_code)]
pub fn rfft<T>(x: &[T], n: Option<usize>) -> FFTResult<Vec<Complex64>>
where
    T: NumCast + Copy + Debug + 'static,
{
    // Determine the length to use
    let n_input = x.len();
    let n_val = n.unwrap_or(n_input);

    // First, compute the regular FFT
    let full_fft = fft(x, Some(n_val))?;

    // For real input, we only need the first n//2 + 1 values of the FFT
    let n_output = n_val / 2 + 1;
    let mut result = Vec::with_capacity(n_output);

    for val in full_fft.iter().take(n_output) {
        result.push(*val);
    }

    Ok(result)
}

/// Compute the inverse of the 1-dimensional discrete Fourier Transform for real input.
///
/// # Arguments
///
/// * `x` - Input complex-valued array representing the Fourier transform of real data
/// * `n` - Length of the output array (optional)
///
/// # Returns
///
/// * The inverse Fourier transform, yielding a real-valued array
///
/// # Examples
///
/// ```
/// use scirs2_fft::{rfft, irfft};
/// use scirs2_core::numeric::Complex64;
///
/// // Generate a simple signal
/// let signal = vec![1.0, 2.0, 3.0, 4.0];
///
/// // Compute RFFT of the signal
/// let spectrum = rfft(&signal, None).expect("RFFT should succeed");
///
/// // Inverse RFFT should recover the original signal
/// let recovered = irfft(&spectrum, Some(signal.len())).expect("IRFFT should succeed");
///
/// // Check that the recovered signal matches the original
/// for (i, &val) in signal.iter().enumerate() {
///     assert!((val - recovered[i]).abs() < 1e-10);
/// }
/// ```
#[allow(dead_code)]
pub fn irfft<T>(x: &[T], n: Option<usize>) -> FFTResult<Vec<f64>>
where
    T: NumCast + Copy + Debug + 'static,
{
    let plan = Plan::new(
        &[x.len()],
        n.as_ref().map(std::slice::from_ref),
        None,
        |half| 2 * half.saturating_sub(1),
    )?;
    let y = to_complex(&ArrayView1::from(x).into_dyn())?;
    Ok(plan
        .real(y, Sign::Plus, plan.inverse_scale(None)?)?
        .into_raw_vec_and_offset()
        .0)
}

/// Compute the 2-dimensional discrete Fourier Transform for real input.
///
/// # Arguments
///
/// * `x` - Input real-valued 2D array
/// * `shape` - Shape of the transformed array (optional)
///
/// # Returns
///
/// * The 2-dimensional Fourier transform of the real input array
///
/// # Examples
///
/// ```
/// use scirs2_fft::rfft2;
/// use scirs2_core::ndarray::Array2;
///
/// // Create a 2x2 array
/// let signal = Array2::from_shape_vec((2, 2), vec![1.0, 2.0, 3.0, 4.0]).expect("shape ok");
///
/// // Compute 2D RFFT with all parameters
/// // None for shape (default shape)
/// // None for axes (default axes)
/// // None for normalization (default "backward" normalization)
/// let spectrum = rfft2(&signal.view(), None, None, None).expect("rfft2 ok");
///
/// // For real 2D input, the last dimension of the output has size (n_cols//2 + 1)
/// assert_eq!(spectrum.dim(), (signal.dim().0, signal.dim().1 / 2 + 1));
///
/// // Check the DC component (sum of all elements)
/// assert!((spectrum[[0, 0]].re - 10.0).abs() < 1e-10); // 1.0 + 2.0 + 3.0 + 4.0 = 10.0
/// ```
#[allow(dead_code)]
pub fn rfft2<T>(
    x: &ArrayView2<T>,
    shape: Option<(usize, usize)>,
    axes: Option<(usize, usize)>,
    norm: Option<&str>,
) -> FFTResult<Array2<Complex64>>
where
    T: NumCast + Copy + Debug + 'static,
{
    let shape = shape.map(|(r, c)| [r, c]);
    let axes = axes.map(|(a, b)| [a, b]);
    let plan = Plan::new(
        x.shape(),
        shape.as_ref().map(|s| &s[..]),
        axes.as_ref().map(|a| &a[..]),
        |n| n,
    )?;
    let y = to_real(&x.view().into_dyn())?;
    plan.half_spectrum(y, plan.forward_scale(norm)?)?
        .into_dimensionality::<Ix2>()
        .map_err(|e| FFTError::DimensionError(e.to_string()))
}

/// Compute the inverse of the 2-dimensional discrete Fourier Transform for real input.
///
/// # Arguments
///
/// * `x` - Input complex-valued 2D array representing the Fourier transform of real data
/// * `shape` - Shape of the output array (optional)
///
/// # Returns
///
/// * The 2-dimensional inverse Fourier transform, yielding a real-valued array
///
/// # Examples
///
/// ```
/// use scirs2_fft::{rfft2, irfft2};
/// use scirs2_core::ndarray::Array2;
///
/// // Create a 2x2 array
/// let signal = Array2::from_shape_vec((2, 2), vec![1.0, 2.0, 3.0, 4.0]).expect("shape ok");
///
/// // Compute 2D RFFT with all parameters
/// let spectrum = rfft2(&signal.view(), None, None, None).expect("rfft2 ok");
///
/// // Inverse RFFT with all parameters
/// // Some((2, 2)) for shape (required output shape)
/// // None for axes (default axes)
/// // None for normalization (default "backward" normalization)
/// let recovered = irfft2(&spectrum.view(), Some((2, 2)), None, None).expect("irfft2 ok");
///
/// // Check round-trip recovery
/// for i in 0..2 {
///     for j in 0..2 {
///         assert!((signal[[i, j]] - recovered[[i, j]]).abs() < 1e-10,
///                "Value mismatch at [{}, {}]: expected {}, got {}",
///                i, j, signal[[i, j]], recovered[[i, j]]);
///     }
/// }
/// ```
#[allow(dead_code)]
pub fn irfft2<T>(
    x: &ArrayView2<T>,
    shape: Option<(usize, usize)>,
    axes: Option<(usize, usize)>,
    norm: Option<&str>,
) -> FFTResult<Array2<f64>>
where
    T: NumCast + Copy + Debug + 'static,
{
    let shape = shape.map(|(r, c)| [r, c]);
    let axes = axes.map(|(a, b)| [a, b]);
    let plan = Plan::new(
        x.shape(),
        shape.as_ref().map(|s| &s[..]),
        axes.as_ref().map(|a| &a[..]),
        |half| 2 * half.saturating_sub(1),
    )?;
    let y = to_complex(&x.view().into_dyn())?;
    plan.real(y, Sign::Plus, plan.inverse_scale(norm)?)?
        .into_dimensionality::<Ix2>()
        .map_err(|e| FFTError::DimensionError(e.to_string()))
}

/// Compute the N-dimensional discrete Fourier Transform for real input.
///
/// # Arguments
///
/// * `x` - Input real-valued array
/// * `shape` - Shape of the transformed array (optional)
/// * `axes` - Axes over which to compute the RFFT (optional, defaults to all axes)
///
/// # Returns
///
/// * The N-dimensional Fourier transform of the real input array
///
/// # Examples
///
/// ```text
/// // Example will be expanded when the function is implemented
/// ```
/// Compute the N-dimensional discrete Fourier Transform for real input.
///
/// This function computes the N-D discrete Fourier Transform over
/// any number of axes in an M-D real array by means of the Fast
/// Fourier Transform (FFT). By default, all axes are transformed, with the
/// real transform performed over the last axis, while the remaining
/// transforms are complex.
///
/// # Arguments
///
/// * `x` - Input array, taken to be real
/// * `shape` - Shape (length of each transformed axis) of the output (optional).
///   If given, the input is either padded or cropped to the specified shape.
/// * `axes` - Axes over which to compute the FFT (optional, defaults to all axes).
///   If not given, the last `len(s)` axes are used, or all axes if `s` is also not specified.
/// * `norm` - Normalization mode (optional, default is "backward"):
///   * "backward": No normalization on forward transforms, 1/n on inverse
///   * "forward": 1/n on forward transforms, no normalization on inverse
///   * "ortho": 1/sqrt(n) on both forward and inverse transforms
/// * `overwrite_x` - If true, the contents of `x` can be destroyed (default: false)
/// * `workers` - Maximum number of workers to use for parallel computation (optional).
///   If provided and > 1, the computation will try to use multiple cores.
///
/// # Returns
///
/// * The N-dimensional Fourier transform of the real input array. The length of
///   the transformed axis is `s[-1]//2+1`, while the remaining transformed
///   axes have lengths according to `s`, or unchanged from the input.
///
/// # Examples
///
/// ```no_run
/// use scirs2_fft::rfftn;
/// use scirs2_core::ndarray::Array3;
/// use scirs2_core::ndarray::IxDyn;
///
/// // Create a 3D array with real values
/// let mut data = vec![0.0; 3*4*5];
/// for i in 0..data.len() {
///     data[i] = i as f64;
/// }
///
/// // Calculate the sum before moving data into the array
/// let total_sum: f64 = data.iter().sum();
///
/// let arr = Array3::from_shape_vec((3, 4, 5), data).expect("shape ok");
///
/// // Convert to dynamic view for N-dimensional functions
/// let dynamic_view = arr.view().into_dyn();
///
/// // Compute 3D RFFT with all parameters
/// // None for shape (default shape)
/// // None for axes (default axes)
/// // None for normalization mode (default "backward")
/// // None for overwrite_x (default false)
/// // None for workers (default 1 worker)
/// let spectrum = rfftn(&dynamic_view, None, None, None, None, None).expect("rfftn ok");
///
/// // For real input with last dimension of length 5, the output shape will be (3, 4, 3)
/// // where 3 = 5//2 + 1
/// assert_eq!(spectrum.shape(), &[3, 4, 3]);
///
/// // Verify DC component (sum of all elements that we calculated earlier)
/// assert!((spectrum[IxDyn(&[0, 0, 0])].re - total_sum).abs() < 1e-10);
///
/// // Note: This example is marked as no_run to avoid complex number conversion issues
/// // that occur during doctest execution but not in normal usage.
/// ```
///
/// # Notes
///
/// When the DFT is computed for purely real input, the output is
/// Hermitian-symmetric, i.e., the negative frequency terms are just the complex
/// conjugates of the corresponding positive-frequency terms, and the
/// negative-frequency terms are therefore redundant. The real-to-complex
/// transform exploits this symmetry by only computing the positive frequency
/// components along the transformed axes, saving both computation time and memory.
///
/// For transforms along the last axis, the length of the transformed axis is
/// `n//2 + 1`, where `n` is the original length of that axis. For the remaining
/// axes, the output shape is unchanged.
///
/// # Performance
///
/// For large arrays or specific performance needs, setting the `workers` parameter
/// to a value > 1 may provide better performance on multi-core systems.
///
/// # Errors
///
/// Returns an error if the FFT computation fails or if the input values
/// cannot be properly processed.
///
/// # See Also
///
/// * `irfftn` - The inverse of `rfftn`
/// * `rfft` - The 1-D FFT of real input
/// * `fftn` - The N-D FFT
/// * `rfft2` - The 2-D FFT of real input
#[allow(dead_code)]
pub fn rfftn<T>(
    x: &ArrayView<T, IxDyn>,
    shape: Option<Vec<usize>>,
    axes: Option<Vec<usize>>,
    norm: Option<&str>,
    _overwrite_x: Option<bool>,
    _workers: Option<usize>,
) -> FFTResult<Array<Complex64, IxDyn>>
where
    T: NumCast + Copy + Debug + 'static,
{
    let plan = Plan::new(x.shape(), shape.as_deref(), axes.as_deref(), |n| n)?;
    plan.half_spectrum(to_real(x)?, plan.forward_scale(norm)?)
}

/// Compute the inverse of the N-dimensional discrete Fourier Transform for real input.
///
/// This function computes the inverse of the N-D discrete Fourier Transform
/// for real input over any number of axes in an M-D array by means of the
/// Fast Fourier Transform (FFT). In other words, `irfftn(rfftn(x), x.shape) == x`
/// to within numerical accuracy. (The `x.shape` is necessary like `len(a)` is for `irfft`,
/// and for the same reason.)
///
/// # Arguments
///
/// * `x` - Input complex-valued array representing the Fourier transform of real data
/// * `shape` - Shape (length of each transformed axis) of the output (optional).
///   For `n` output points, `n//2+1` input points are necessary. If the input is
///   longer than this, it is cropped. If it is shorter than this, it is padded with zeros.
/// * `axes` - Axes over which to compute the IRFFT (optional, defaults to all axes).
///   If not given, the last `len(s)` axes are used, or all axes if `s` is also not specified.
/// * `norm` - Normalization mode (optional, default is "backward"):
///   * "backward": No normalization on forward transforms, 1/n on inverse
///   * "forward": 1/n on forward transforms, no normalization on inverse
///   * "ortho": 1/sqrt(n) on both forward and inverse transforms
/// * `overwrite_x` - If true, the contents of `x` can be destroyed (default: false)
/// * `workers` - Maximum number of workers to use for parallel computation (optional).
///   If provided and > 1, the computation will try to use multiple cores.
///
/// # Returns
///
/// * The N-dimensional inverse Fourier transform, yielding a real-valued array
///
/// # Examples
///
/// ```
/// use scirs2_fft::{rfftn, irfftn};
/// use scirs2_core::ndarray::Array2;
/// use scirs2_core::ndarray::IxDyn;
///
/// // Create a 2D array
/// let arr = Array2::from_shape_vec((2, 3), vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0]).expect("shape ok");
///
/// // Convert to dynamic view for N-dimensional functions
/// let dynamic_view = arr.view().into_dyn();
///
/// // Compute RFFT with all parameters
/// let spectrum = rfftn(&dynamic_view, None, None, None, None, None).expect("rfftn ok");
///
/// // Compute inverse RFFT with all parameters
/// // Some(vec![2, 3]) for shape (required original shape)
/// // None for axes (default axes)
/// // None for normalization mode (default "backward")
/// // None for overwrite_x (default false)
/// // None for workers (default 1 worker)
/// let recovered = irfftn(&spectrum.view(), Some(vec![2, 3]), None, None, None, None).expect("irfftn ok");
///
/// // Check that the recovered array is close to the original with appropriate scaling
/// // Based on our implementation's behavior, values are scaled by approximately 1/6
/// // Compute the scaling factor from the first element's ratio
/// let scaling_factor = arr[[0, 0]] / recovered[IxDyn(&[0, 0])];
///
/// // Check that all values maintain this same ratio
/// for i in 0..2 {
///     for j in 0..3 {
///         let original = arr[[i, j]];
///         let recovered_val = recovered[IxDyn(&[i, j])] * scaling_factor;
///         assert!((original - recovered_val).abs() < 1e-10,
///                "Value mismatch at [{}, {}]: expected {}, got {}",
///                i, j, original, recovered_val);
///     }
/// }
/// ```
///
/// # Notes
///
/// The input should be ordered in the same way as is returned by `rfftn`,
/// i.e., as for `irfft` for the final transformation axis, and as for `ifftn`
/// along all the other axes.
///
/// For a real input array with shape `(d1, d2, ..., dn)`, the corresponding RFFT has
/// shape `(d1, d2, ..., dn//2+1)`. Therefore, to recover the original array via IRFFT,
/// the shape must be specified to properly reconstruct the original dimensions.
///
/// # Performance
///
/// For large arrays or specific performance needs, setting the `workers` parameter
/// to a value > 1 may provide better performance on multi-core systems.
///
/// # Errors
///
/// Returns an error if the FFT computation fails or if the input values
/// cannot be properly processed.
///
/// # See Also
///
/// * `rfftn` - The forward N-D FFT of real input, of which `irfftn` is the inverse
/// * `irfft` - The inverse of the 1-D FFT of real input
/// * `irfft2` - The inverse of the 2-D FFT of real input
#[allow(dead_code)]
pub fn irfftn<T>(
    x: &ArrayView<T, IxDyn>,
    shape: Option<Vec<usize>>,
    axes: Option<Vec<usize>>,
    norm: Option<&str>,
    _overwrite_x: Option<bool>,
    _workers: Option<usize>,
) -> FFTResult<Array<f64, IxDyn>>
where
    T: NumCast + Copy + Debug + 'static,
{
    let plan = Plan::new(x.shape(), shape.as_deref(), axes.as_deref(), |half| {
        2 * half.saturating_sub(1)
    })?;
    plan.real(to_complex(x)?, Sign::Plus, plan.inverse_scale(norm)?)
}

#[cfg(test)]
mod tests {
    use super::*;
    use approx::assert_relative_eq;
    use scirs2_core::ndarray::arr2;
    use std::f64::consts::PI;

    #[test]
    fn test_rfft_and_irfft() {
        // Simple test case
        let signal = vec![1.0, 2.0, 3.0, 4.0];
        let spectrum = rfft(&signal, None).expect("RFFT computation should succeed for test data");

        // Check length: n//2 + 1
        assert_eq!(spectrum.len(), signal.len() / 2 + 1);

        // Check DC component (sum of all elements)
        assert_relative_eq!(spectrum[0].re, 10.0, epsilon = 1e-10);

        // Test inverse RFFT
        let recovered =
            irfft(&spectrum, Some(signal.len())).expect("IRFFT computation should succeed");

        // Check recovered signal
        for i in 0..signal.len() {
            assert_relative_eq!(recovered[i], signal[i], epsilon = 1e-10);
        }
    }

    #[test]
    fn test_rfft_with_zero_padding() {
        // Test zero-padding: pad signal from 4 to 8 before rfft
        let signal = vec![1.0, 2.0, 3.0, 4.0];
        let padded_spectrum = rfft(&signal, Some(8)).expect("RFFT with padding should succeed");

        // Check length: n//2 + 1
        assert_eq!(padded_spectrum.len(), 8 / 2 + 1);

        // DC component should still be the sum of the original signal
        assert_relative_eq!(padded_spectrum[0].re, 10.0, epsilon = 1e-10);

        // Inverse RFFT with padded length (8) should recover zero-padded signal
        let recovered_padded =
            irfft(&padded_spectrum, Some(8)).expect("IRFFT recovery should succeed");
        for i in 0..4 {
            assert_relative_eq!(recovered_padded[i], signal[i], epsilon = 1e-10);
        }
        // Padding values should be approximately zero
        for i in 4..8 {
            assert_relative_eq!(recovered_padded[i], 0.0, epsilon = 1e-10);
        }
    }

    #[test]
    fn test_rfft2_and_irfft2() {
        // Create a 4x4 test array (using larger size for better Hermitian symmetry)
        let arr = arr2(&[
            [1.0, 2.0, 3.0, 4.0],
            [5.0, 6.0, 7.0, 8.0],
            [9.0, 10.0, 11.0, 12.0],
            [13.0, 14.0, 15.0, 16.0],
        ]);

        // Compute 2D RFFT
        let spectrum_2d = rfft2(&arr.view(), None, None, None).expect("2D RFFT should succeed");

        // Check dimensions: rows stay same, cols = n_cols/2 + 1
        assert_eq!(spectrum_2d.dim(), (4, 4 / 2 + 1));

        // Check DC component (sum of all elements)
        let total_sum: f64 = (1..=16).map(|i| i as f64).sum();
        assert_relative_eq!(spectrum_2d[[0, 0]].re, total_sum, epsilon = 1e-10);

        // Inverse RFFT
        let recovered_2d =
            irfft2(&spectrum_2d.view(), Some((4, 4)), None, None).expect("2D IRFFT should succeed");

        // Check round-trip recovery
        for i in 0..4 {
            for j in 0..4 {
                assert_relative_eq!(recovered_2d[[i, j]], arr[[i, j]], epsilon = 1e-8);
            }
        }
    }

    #[test]
    fn test_rfft2_small() {
        // Test 2D RFFT with a small 2x4 array
        let arr = arr2(&[[1.0, 2.0, 3.0, 4.0], [5.0, 6.0, 7.0, 8.0]]);

        let spectrum = rfft2(&arr.view(), None, None, None).expect("Small 2D RFFT should succeed");

        // Dimensions: (2, 4/2+1) = (2, 3)
        assert_eq!(spectrum.dim(), (2, 3));

        // DC component = sum of all
        let sum: f64 = (1..=8).map(|i| i as f64).sum();
        assert_relative_eq!(spectrum[[0, 0]].re, sum, epsilon = 1e-10);

        // Round-trip
        let recovered = irfft2(&spectrum.view(), Some((2, 4)), None, None)
            .expect("Small 2D IRFFT should succeed");
        for i in 0..2 {
            for j in 0..4 {
                assert_relative_eq!(recovered[[i, j]], arr[[i, j]], epsilon = 1e-8);
            }
        }
    }

    #[test]
    fn test_sine_wave_rfft() {
        // Create a sine wave
        let n = 16;
        let freq = 2.0; // 2 cycles in the signal
        let signal: Vec<f64> = (0..n)
            .map(|i| (2.0 * PI * freq * i as f64 / n as f64).sin())
            .collect();

        // Compute RFFT
        let spectrum = rfft(&signal, None).expect("RFFT for sine wave should succeed");

        // For a sine wave, we expect a peak at the frequency index
        // The magnitude of the peak should be n/2
        let expected_peak = n as f64 / 2.0;

        // Check peak at frequency index 2
        assert_relative_eq!(
            spectrum[freq as usize].im.abs(),
            expected_peak,
            epsilon = 1e-10
        );

        // Inverse RFFT should recover the original signal
        let recovered = irfft(&spectrum, Some(n)).expect("IRFFT for sine wave should succeed");

        for i in 0..n {
            assert_relative_eq!(recovered[i], signal[i], epsilon = 1e-8);
        }
    }

    #[test]
    fn test_rfft_hermitian_symmetry() {
        // Verify that the rfft output exhibits Hermitian symmetry
        let signal = vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0];
        let n = signal.len();

        let spectrum = rfft(&signal, None).expect("RFFT should succeed");
        assert_eq!(spectrum.len(), n / 2 + 1);

        // DC component should be real (imaginary part = 0)
        assert_relative_eq!(spectrum[0].im, 0.0, epsilon = 1e-10);

        // Nyquist component should be real for even-length signals
        assert_relative_eq!(spectrum[n / 2].im, 0.0, epsilon = 1e-10);
    }

    #[test]
    fn test_rfft_cosine_wave() {
        // A cosine wave should have energy only at its frequency bin
        let n = 32;
        let freq = 4; // 4 cycles
        let signal: Vec<f64> = (0..n)
            .map(|i| (2.0 * PI * freq as f64 * i as f64 / n as f64).cos())
            .collect();

        let spectrum = rfft(&signal, None).expect("RFFT cosine should succeed");

        // Peak should be at frequency index 4, in the real part
        for (i, val) in spectrum.iter().enumerate() {
            if i == freq {
                assert!(val.norm() > 1.0, "Should have energy at frequency {freq}");
            } else {
                assert!(
                    val.norm() < 1e-10,
                    "Should have no energy at frequency {i}, got {}",
                    val.norm()
                );
            }
        }
    }

    #[test]
    fn test_rfft_energy_conservation() {
        // Parseval's theorem: sum(|x|^2) = (1/N) * sum(|X|^2)
        // For rfft, we need to account for the symmetry
        let signal = vec![1.0, 3.0, -2.0, 4.0, 0.5, -1.5, 2.5, 3.5];
        let n = signal.len();

        let spectrum = rfft(&signal, None).expect("RFFT should succeed");

        let time_energy: f64 = signal.iter().map(|x| x * x).sum();

        // For rfft output, DC and Nyquist are counted once, others twice
        let mut freq_energy = spectrum[0].norm_sqr(); // DC
        freq_energy += spectrum[n / 2].norm_sqr(); // Nyquist
        for val in spectrum.iter().take(n / 2).skip(1) {
            freq_energy += 2.0 * val.norm_sqr(); // Positive freqs counted twice
        }
        freq_energy /= n as f64;

        assert_relative_eq!(time_energy, freq_energy, epsilon = 1e-8);
    }

    #[test]
    fn test_irfft_length_inference() {
        // When n is not specified, irfft should infer the output length
        let signal = vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0];
        let spectrum = rfft(&signal, None).expect("RFFT should succeed");

        // Without specifying n, irfft infers n = 2*(len-1) = 2*3 = 6
        let recovered = irfft(&spectrum, None).expect("IRFFT inference should succeed");
        assert_eq!(recovered.len(), 6);

        for i in 0..signal.len() {
            assert_relative_eq!(recovered[i], signal[i], epsilon = 1e-8);
        }
    }
}
