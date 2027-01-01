//! Modified Discrete Cosine Transform (MDCT) and Modified Discrete Sine Transform (MDST)
//!
//! The MDCT and MDST are lapped transforms based on the DCT/DST that are widely used
//! in audio coding (MP3, AAC, Vorbis) due to their perfect reconstruction properties
//! with overlapping windows.

use scirs2_core::ndarray::{Array1, ArrayBase, Data};
use std::f64::consts::PI;

use crate::error::{FFTError, FFTResult};
use crate::window::Window;

/// Argument of the sine and the cosine in transforms of `2 half` values: J. P.
/// Princen and A. B. Bradley, "Analysis/synthesis filter bank design based on
/// time domain aliasing cancellation", IEEE Trans. ASSP 34 (1986) 1153-1161.
fn angle(i: usize, k: usize, half: usize) -> f64 {
    // (2i + 1 + half) (2k + 1) / (4 half) of π, reduced to one period
    let period = 8 * half;
    PI * (((2 * i + 1 + half) * (2 * k + 1)) % period) as f64 / (4 * half) as f64
}

/// Compute the Modified Discrete Cosine Transform (MDCT)
///
/// The MDCT is a lapped transform with 50% overlap between consecutive blocks.
/// It is critically sampled and allows perfect reconstruction, see [`mdct_overlap_add`].
///
/// The factor is `sqrt(4/n)`, with which [`imdct`] returns each half of a block plus or minus its
/// mirror image if there is no window.
///
/// # Arguments
///
/// * `x` - Input signal
/// * `n` - Transform size (output will be n/2 coefficients)
/// * `window` - Window function to apply
///
/// # Returns
///
/// MDCT coefficients (n/2 values)
///
/// # Example
///
/// ```
/// use scirs2_core::ndarray::array;
/// use scirs2_fft::mdct::mdct;
/// use scirs2_fft::window::Window;
///
/// let signal = array![1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0];
/// let mdct_result = mdct(&signal, 8, Some(Window::Hann)).expect("Operation failed");
/// assert_eq!(mdct_result.len(), 4); // Output is half the transform size
/// ```
#[allow(dead_code)]
pub fn mdct<S>(
    x: &ArrayBase<S, scirs2_core::ndarray::Ix1>,
    n: usize,
    window: Option<Window>,
) -> FFTResult<Array1<f64>>
where
    S: Data<Elem = f64>,
{
    if !n.is_multiple_of(2) {
        return Err(FFTError::ValueError("MDCT size must be even".to_string()));
    }

    if x.len() != n {
        return Err(FFTError::ValueError(format!(
            "Input length {} does not match MDCT size {}",
            x.len(),
            n
        )));
    }

    let half_n = n / 2;
    let mut result = Array1::zeros(half_n);

    // Apply window if specified
    let windowed = if let Some(win) = window {
        let win_coeffs = crate::window::get_window(win, n, true)?;
        x.to_owned() * &win_coeffs
    } else {
        x.to_owned()
    };

    // Compute MDCT coefficients
    for k in 0..half_n {
        let mut sum = 0.0;
        for n_idx in 0..n {
            let angle = angle(n_idx, k, half_n);
            sum += windowed[n_idx] * angle.cos();
        }
        result[k] = sum * (2.0 / half_n as f64).sqrt();
    }

    Ok(result)
}

/// Compute the Inverse Modified Discrete Cosine Transform (IMDCT)
///
/// The IMDCT reconstructs a signal from MDCT coefficients.
/// To achieve perfect reconstruction, overlapping blocks must be properly combined.
///
/// # Arguments
///
/// * `x` - MDCT coefficients
/// * `window` - Window function to apply (should match the forward transform)
///
/// # Returns
///
/// Reconstructed signal (2 * input length)
///
/// # Example
///
/// ```
/// use scirs2_core::ndarray::array;
/// use scirs2_fft::mdct::{mdct, imdct};
/// use scirs2_fft::window::Window;
///
/// let signal = array![1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0];
/// let mdct_coeffs = mdct(&signal, 8, Some(Window::Hann)).expect("Operation failed");
/// let reconstructed = imdct(&mdct_coeffs, Some(Window::Hann)).expect("Operation failed");
/// assert_eq!(reconstructed.len(), 8); // Output is twice the input length
/// ```
#[allow(dead_code)]
pub fn imdct<S>(
    x: &ArrayBase<S, scirs2_core::ndarray::Ix1>,
    window: Option<Window>,
) -> FFTResult<Array1<f64>>
where
    S: Data<Elem = f64>,
{
    let half_n = x.len();
    let n = half_n * 2;
    let mut result = Array1::zeros(n);

    // Compute IMDCT values
    for n_idx in 0..n {
        let mut sum = 0.0;
        for k in 0..half_n {
            let angle = angle(n_idx, k, half_n);
            sum += x[k] * angle.cos();
        }
        result[n_idx] = sum * (2.0 / half_n as f64).sqrt();
    }

    // Apply window if specified
    if let Some(win) = window {
        let win_coeffs = crate::window::get_window(win, n, true)?;
        result *= &win_coeffs;
    }

    Ok(result)
}

/// Modified Discrete Sine Transform (MDST)
///
/// The MDST is similar to MDCT but uses sine basis functions.
/// It is less commonly used than MDCT but provides similar properties.
///
/// # Arguments
///
/// * `x` - Input signal
/// * `n` - Transform size (output will be n/2 coefficients)
/// * `window` - Window function to apply
///
/// # Returns
///
/// MDST coefficients (n/2 values)
#[allow(dead_code)]
pub fn mdst<S>(
    x: &ArrayBase<S, scirs2_core::ndarray::Ix1>,
    n: usize,
    window: Option<Window>,
) -> FFTResult<Array1<f64>>
where
    S: Data<Elem = f64>,
{
    if !n.is_multiple_of(2) {
        return Err(FFTError::ValueError("MDST size must be even".to_string()));
    }

    if x.len() != n {
        return Err(FFTError::ValueError(format!(
            "Input length {} does not match MDST size {}",
            x.len(),
            n
        )));
    }

    let half_n = n / 2;
    let mut result = Array1::zeros(half_n);

    // Apply window if specified
    let windowed = if let Some(win) = window {
        let win_coeffs = crate::window::get_window(win, n, true)?;
        x.to_owned() * &win_coeffs
    } else {
        x.to_owned()
    };

    // Compute MDST coefficients
    for k in 0..half_n {
        let mut sum = 0.0;
        for n_idx in 0..n {
            let angle = angle(n_idx, k, half_n);
            sum += windowed[n_idx] * angle.sin();
        }
        result[k] = sum * (2.0 / half_n as f64).sqrt();
    }

    Ok(result)
}

/// Inverse Modified Discrete Sine Transform (IMDST)
///
/// Reconstructs a signal from MDST coefficients.
///
/// # Arguments
///
/// * `x` - MDST coefficients
/// * `window` - Window function to apply (should match the forward transform)
///
/// # Returns
///
/// Reconstructed signal (2 * input length)
#[allow(dead_code)]
pub fn imdst<S>(
    x: &ArrayBase<S, scirs2_core::ndarray::Ix1>,
    window: Option<Window>,
) -> FFTResult<Array1<f64>>
where
    S: Data<Elem = f64>,
{
    let half_n = x.len();
    let n = half_n * 2;
    let mut result = Array1::zeros(n);

    // Compute IMDST values
    for n_idx in 0..n {
        let mut sum = 0.0;
        for k in 0..half_n {
            let angle = angle(n_idx, k, half_n);
            sum += x[k] * angle.sin();
        }
        result[n_idx] = sum * (2.0 / half_n as f64).sqrt();
    }

    // Apply window if specified
    if let Some(win) = window {
        let win_coeffs = crate::window::get_window(win, n, true)?;
        result *= &win_coeffs;
    }

    Ok(result)
}

/// Perform overlap-add reconstruction from MDCT coefficients
///
/// Block `i` must be the [`mdct`] of `x[i * hop_size..(i + 2) * hop_size]`. Where two blocks
/// overlap, the mirror images that [`imdct`] leaves cancel, and the result is `x` for every window:
/// the sum is divided by the sum of the squares of the window, which is 1 for `Cosine`.
///
/// The first and the last `hop_size` values belong to one block only. They still have the mirror
/// image in them; to get a whole signal back, put `hop_size` zeros before and after it.
///
/// # Arguments
///
/// * `blocks` - MDCT coefficient blocks
/// * `window` - Window function used in the forward transform
/// * `hop_size` - Hop size between consecutive blocks, the number of coefficients of a block
///
/// # Returns
///
/// Reconstructed signal of `(blocks.len() + 1) * hop_size` values
///
/// # Errors
///
/// If there is no block, if the blocks differ in length, or if `hop_size` is not their length: the
/// mirror images cancel with no other.
///
/// # Example
///
/// ```
/// use scirs2_core::ndarray::{s, Array1};
/// use scirs2_fft::window::Window;
/// use scirs2_fft::{mdct, mdct_overlap_add};
///
/// let x = Array1::from_shape_fn(32, |i| (i as f64 * 0.7).sin());
/// let window = Some(Window::Cosine);
/// let blocks: Vec<_> = (0..7)
///     .map(|i| mdct(&x.slice(s![4 * i..4 * i + 8]), 8, window.clone()).expect("valid block"))
///     .collect();
/// let y = mdct_overlap_add(&blocks, window, 4).expect("valid blocks");
/// assert!((4..28).all(|i| (x[i] - y[i]).abs() < 1e-14));
/// ```
pub fn mdct_overlap_add(
    blocks: &[Array1<f64>],
    window: Option<Window>,
    hop_size: usize,
) -> FFTResult<Array1<f64>> {
    if blocks.is_empty() {
        return Err(FFTError::ValueError("No blocks provided".to_string()));
    }
    if hop_size == 0 || blocks.iter().any(|b| b.len() != hop_size) {
        return Err(FFTError::ValueError(format!(
            "Every block must have hop_size = {hop_size} coefficients, got {:?}",
            blocks.iter().map(|b| b.len()).collect::<Vec<_>>()
        )));
    }

    let weights = match &window {
        Some(win) => crate::window::get_window(win.clone(), 2 * hop_size, true)?,
        None => Array1::ones(2 * hop_size),
    };
    let squares: Vec<f64> = (0..hop_size)
        .map(|i| weights[i].powi(2) + weights[i + hop_size].powi(2))
        .collect();
    let largest = weights.iter().fold(0.0_f64, |m, w| m.max(w * w));
    if squares.iter().any(|&s| s.is_nan() || s <= 1e-12 * largest) {
        return Err(FFTError::ValueError(format!(
            "The window {window:?} is zero where its neighbour is, too: the signal is lost there"
        )));
    }

    let mut output = Array1::zeros((blocks.len() + 1) * hop_size);
    for (i, block) in blocks.iter().enumerate() {
        for (j, value) in imdct(block, window.clone())?.iter().enumerate() {
            output[i * hop_size + j] += value;
        }
    }
    for i in hop_size..blocks.len() * hop_size {
        output[i] /= squares[i % hop_size];
    }
    Ok(output)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::window::Window;
    use scirs2_core::ndarray::array;

    #[test]
    fn test_mdct_basic() {
        let signal = array![1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0];
        let mdct_result = mdct(&signal, 8, None).expect("Operation failed");

        // MDCT should produce n/2 coefficients
        assert_eq!(mdct_result.len(), 4);
    }

    #[test]
    fn test_mdct_perfect_reconstruction() {
        let signal = array![1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0];
        let window = Some(Window::Hann);

        // Perform MDCT
        let mdct_coeffs = mdct(&signal, 8, window.clone()).expect("Operation failed");

        // Perform IMDCT
        let reconstructed = imdct(&mdct_coeffs, window).expect("Operation failed");

        // For proper reconstruction, we need overlapping blocks
        // This is a simplified test that checks the transform works
        assert_eq!(reconstructed.len(), 8);
    }

    #[test]
    fn test_mdst_basic() {
        let signal = array![1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0];
        let mdst_result = mdst(&signal, 8, None).expect("Operation failed");

        // MDST should produce n/2 coefficients
        assert_eq!(mdst_result.len(), 4);
    }

    #[test]
    fn test_overlap_add() {
        // Create overlapping blocks
        let block1 = array![1.0, 2.0, 3.0, 4.0];
        let block2 = array![2.0, 3.0, 4.0, 5.0];
        let blocks = vec![block1, block2];

        let result = mdct_overlap_add(&blocks, Some(Window::Hann), 4).expect("Operation failed");

        // Check output length
        assert_eq!(result.len(), 12); // (2-1)*4 + 8
    }

    #[test]
    fn overlapping_blocks_give_the_signal_back() {
        use scirs2_core::ndarray::s;
        for half in [1, 2, 3, 8, 25] {
            let n_blocks = 5;
            let x = Array1::from_shape_fn((n_blocks + 1) * half, |i| ((i * i) as f64).sin() + 0.2);
            for window in [
                None,
                Some(Window::Cosine),
                Some(Window::Hann),
                Some(Window::Hamming),
                Some(Window::Kaiser(4.0)),
            ] {
                let cut = |i: usize| x.slice(s![i * half..(i + 2) * half]);
                let blocks: Vec<_> = (0..n_blocks)
                    .map(|i| mdct(&cut(i), 2 * half, window.clone()).expect("mdct"))
                    .collect();
                if half == 1 && matches!(window, Some(Window::Hann)) {
                    // Both values of this window are zero.
                    assert!(mdct_overlap_add(&blocks, window, half).is_err());
                    continue;
                }
                let y = mdct_overlap_add(&blocks, window.clone(), half).expect("add");
                assert_eq!(y.len(), x.len());
                for i in half..n_blocks * half {
                    let what = format!("{half} {window:?} {i}: {} {}", y[i], x[i]);
                    assert!((y[i] - x[i]).abs() < 1e-12, "{what}");
                }
            }
        }
    }

    /// The matrix of type 4 applied to the folded block, with `b` the values from
    /// the second quarter and so on: (-c_r - d, a - b_r)
    #[test]
    fn one_block_follows_the_definition() {
        let x = array![1.0, 2.5, -3.0, 0.5, 2.0, -1.0, 4.0, 1.5];
        let folded = [-x[5] - x[6], -x[4] - x[7], x[0] - x[3], x[1] - x[2]];
        let c = mdct(&x, 8, None).expect("mdct");
        let s = mdst(&x, 8, None).expect("mdst");
        for k in 0..4 {
            let exact: f64 = (0..4)
                .map(|i| folded[i] * (PI / 4.0 * (i as f64 + 0.5) * (k as f64 + 0.5)).cos())
                .sum::<f64>()
                / 2.0_f64.sqrt();
            assert!((c[k] - exact).abs() < 1e-14, "{} {exact}", c[k]);
            let exact: f64 = (0..8)
                .map(|i| x[i] * (PI / 4.0 * (i as f64 + 2.5) * (k as f64 + 0.5)).sin())
                .sum::<f64>()
                / 2.0_f64.sqrt();
            assert!((s[k] - exact).abs() < 1e-14, "{} {exact}", s[k]);
        }
        // Without a window the halves come back minus and plus their mirror images.
        let y = imdct(&c, None).expect("imdct");
        let z = imdst(&s, None).expect("imdst");
        for i in 0..4 {
            assert!((y[i] - (x[i] - x[3 - i])).abs() < 1e-14);
            assert!((y[4 + i] - (x[4 + i] + x[7 - i])).abs() < 1e-14);
            assert!((z[i] - (x[i] + x[3 - i])).abs() < 1e-14);
            assert!((z[4 + i] - (x[4 + i] - x[7 - i])).abs() < 1e-14);
        }
    }

    #[test]
    fn test_mdct_invalid_size() {
        let signal = array![1.0, 2.0, 3.0];
        let result = mdct(&signal, 3, None);
        assert!(result.is_err());
    }
}
