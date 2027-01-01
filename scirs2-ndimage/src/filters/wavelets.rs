//! Wavelet-based filtering and transform operations
//!
//! This module provides discrete wavelet transform (DWT) and related filtering
//! operations for image processing. Wavelets are particularly useful for
//! denoising, compression, and multi-scale analysis.

use scirs2_core::ndarray::{s, Array1, Array2, ArrayView1, ArrayView2, Axis, Dimension};
use scirs2_core::numeric::{Float, FromPrimitive};
use std::fmt::Debug;

use crate::error::{NdimageError, NdimageResult};
use crate::filters::border::correlate_axis;
use crate::filters::wavelet_tables::{BIORTHOGONAL, COIFLETS, DAUBECHIES};
use crate::filters::BorderMode;
use crate::utils::safe_f64_to_float;

/// Wavelet family enumeration
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum WaveletFamily {
    /// Daubechies wavelets
    Daubechies(usize), // Number of vanishing moments
    /// Biorthogonal wavelets
    Biorthogonal(usize, usize), // Orders of the splines: (reconstruction, decomposition)
    /// Coiflets
    Coiflets(usize), // Number of vanishing moments: 2, 4, 6, 8 or 10
    /// Haar wavelet (simplest case)
    Haar,
}

/// Wavelet filter coefficients
#[derive(Debug, Clone)]
pub struct WaveletFilter<T> {
    /// Low-pass decomposition filter (scaling function)
    pub low_dec: Vec<T>,
    /// High-pass decomposition filter (wavelet function)
    pub high_dec: Vec<T>,
    /// Low-pass reconstruction filter
    pub low_rec: Vec<T>,
    /// High-pass reconstruction filter
    pub high_rec: Vec<T>,
}

impl<T> WaveletFilter<T>
where
    T: Float + FromPrimitive,
{
    /// Create wavelet filter coefficients for a given family
    pub fn new(family: WaveletFamily) -> NdimageResult<Self> {
        match family {
            WaveletFamily::Haar => Self::haar(),
            WaveletFamily::Daubechies(n) => Self::daubechies(n),
            WaveletFamily::Coiflets(n) => Self::coiflets(n),
            WaveletFamily::Biorthogonal(nr, nd) => Self::biorthogonal(nr, nd),
        }
    }

    /// Haar wavelet coefficients
    fn haar() -> NdimageResult<Self> {
        let s = std::f64::consts::FRAC_1_SQRT_2;
        Self::from_f64([&[s, s], &[-s, s], &[s, s], &[s, -s]])
    }

    /// Daubechies wavelet coefficients
    fn daubechies(n: usize) -> NdimageResult<Self> {
        match n {
            1 => Self::haar(),
            2..=15 => Self::orthogonal(DAUBECHIES[n - 1]),
            _ => Err(NdimageError::NotImplementedError(format!(
                "Daubechies wavelet with {n} vanishing moments not implemented. Supported: 1-15"
            ))),
        }
    }

    /// Coiflets wavelet coefficients
    fn coiflets(n: usize) -> NdimageResult<Self> {
        match n {
            2 | 4 | 6 | 8 | 10 => Self::orthogonal(COIFLETS[n / 2 - 1]),
            _ => Err(NdimageError::NotImplementedError(format!(
                "Coiflets wavelet with {n} vanishing moments not implemented. Supported: 2, 4, 6, 8, 10"
            ))),
        }
    }

    /// Biorthogonal wavelet coefficients
    fn biorthogonal(nr: usize, nd: usize) -> NdimageResult<Self> {
        let entry = BIORTHOGONAL
            .iter()
            .find(|pair| (pair.0, pair.1) == (nr, nd));
        let Some(&(_, _, low_dec, low_rec)) = entry else {
            let known: Vec<String> = BIORTHOGONAL
                .iter()
                .map(|pair| format!("({},{})", pair.0, pair.1))
                .collect();
            return Err(NdimageError::NotImplementedError(format!(
                "Biorthogonal wavelet ({nr}, {nd}) is not implemented. Supported variants: {}",
                known.join(", ")
            )));
        };
        // All filters get one even length. Zeros in front put the centre of the product of the
        // two low passes at the position `length - 1`, the delay that `idwt_1d` removes.
        let length = low_dec.len().max(low_rec.len()).next_multiple_of(2);
        let front = (length - low_dec.len()).div_ceil(2);
        let padded = |filter: &[f64], front: usize| {
            let mut result = vec![0.0; length];
            result[front..front + filter.len()].copy_from_slice(filter);
            result
        };
        let low_dec_padded = padded(low_dec, front);
        let low_rec_padded = padded(
            low_rec,
            length - (low_dec.len() + low_rec.len()) / 2 - front,
        );
        let high_dec = alternating(low_rec_padded.iter(), 1.0);
        let high_rec = alternating(low_dec_padded.iter(), -1.0);
        Self::from_f64([&low_dec_padded, &high_dec, &low_rec_padded, &high_rec])
    }

    /// Filters of an orthogonal wavelet from its low pass: the high pass is the alternating flip,
    /// the filters of the reconstruction are those of the decomposition in reverse order
    fn orthogonal(low_dec: &[f64]) -> NdimageResult<Self> {
        let high_dec = alternating(low_dec.iter().rev(), 1.0);
        let reversed = |filter: &[f64]| filter.iter().rev().copied().collect::<Vec<_>>();
        Self::from_f64([low_dec, &high_dec, &reversed(low_dec), &reversed(&high_dec)])
    }

    fn from_f64(filters: [&[f64]; 4]) -> NdimageResult<Self> {
        let convert = |filter: &[f64]| -> NdimageResult<Vec<T>> {
            filter.iter().map(|&x| safe_f64_to_float(x)).collect()
        };
        Ok(Self {
            low_dec: convert(filters[0])?,
            high_dec: convert(filters[1])?,
            low_rec: convert(filters[2])?,
            high_rec: convert(filters[3])?,
        })
    }

    /// The length of the filters, which has to be the same even number for all four
    fn length(&self) -> NdimageResult<usize> {
        let length = self.low_dec.len();
        let equal = [&self.high_dec, &self.low_rec, &self.high_rec]
            .iter()
            .all(|filter| filter.len() == length);
        if !equal || length == 0 || !length.is_multiple_of(2) {
            return Err(NdimageError::InvalidInput(
                "The four filters of a wavelet must have one even length; pad them with zeros"
                    .into(),
            ));
        }
        Ok(length)
    }
}

/// The filter with its signs changed at every second position
fn alternating<'a>(filter: impl Iterator<Item = &'a f64>, first: f64) -> Vec<f64> {
    filter
        .enumerate()
        .map(|(i, x)| {
            if i.is_multiple_of(2) {
                first * x
            } else {
                -first * x
            }
        })
        .collect()
}

/// 1D Discrete Wavelet Transform
///
/// Returns the approximation and the detail, `(signal.len() + filter length - 1) / 2` values
/// each: `low[i]` is the sum of `low_dec[k] * signal[2 * i + 1 - k]`, where `mode` provides the
/// samples outside of the signal. These are the coefficients of scirs2-signal, and [`idwt_1d`]
/// gives the signal back from them for every mode.
pub fn dwt_1d<T>(
    signal: &ArrayView1<T>,
    wavelet: &WaveletFilter<T>,
    mode: BorderMode,
) -> NdimageResult<(Array1<T>, Array1<T>)>
where
    T: Float + FromPrimitive + Debug + Clone + Send + Sync + 'static,
{
    let n = signal.len();
    if n < 2 {
        return Err(NdimageError::InvalidInput(
            "Signal must have at least 2 elements".into(),
        ));
    }
    let length = wavelet.length()?;
    let sources = mode.extended_axis(n, length - 2, length - 1);
    let extended: Vec<T> = sources
        .into_iter()
        .map(|source| source.map_or(T::zero(), |i| signal[i]))
        .collect();
    let count = (n + length - 1) / 2;
    let filtered = |filter: &[T]| -> Array1<T> {
        extended
            .windows(length)
            .step_by(2)
            .take(count)
            .map(|window| {
                window
                    .iter()
                    .zip(filter.iter().rev())
                    .fold(T::zero(), |sum, (&x, &h)| sum + x * h)
            })
            .collect()
    };
    Ok((filtered(&wavelet.low_dec), filtered(&wavelet.high_dec)))
}

/// 1D Inverse Discrete Wavelet Transform
///
/// Returns the `2 * low.len() + 2 - filter length` samples that the coefficients determine. For
/// a signal of odd length that is one sample more than it had: the coefficients do not tell the
/// two cases apart.
pub fn idwt_1d<T>(
    low: &ArrayView1<T>,
    high: &ArrayView1<T>,
    wavelet: &WaveletFilter<T>,
) -> NdimageResult<Array1<T>>
where
    T: Float + FromPrimitive + Debug + Clone + Send + Sync + 'static,
{
    if low.len() != high.len() {
        return Err(NdimageError::InvalidInput(
            "Low and high frequency components must have the same length".into(),
        ));
    }
    let length = wavelet.length()?;
    if 2 * low.len() < length {
        return Err(NdimageError::InvalidInput(format!(
            "A filter of {length} elements needs at least {} coefficients, got {}",
            length / 2,
            low.len()
        )));
    }

    let mut sum = vec![T::zero(); 2 * low.len() + length];
    for (i, (&a, &d)) in low.iter().zip(high).enumerate() {
        let filters = wavelet.low_rec.iter().zip(&wavelet.high_rec);
        for (target, (&l, &h)) in sum[2 * i..].iter_mut().zip(filters) {
            *target = *target + a * l + d * h;
        }
    }
    // The decomposition and the reconstruction together delay the signal by `length - 2` samples
    let samples = sum[length - 2..].iter().take(2 * low.len() + 2 - length);
    Ok(samples.copied().collect())
}

/// Transform all lanes of an image along an axis
fn dwt_axis<T>(
    image: &ArrayView2<T>,
    axis: Axis,
    wavelet: &WaveletFilter<T>,
    mode: BorderMode,
) -> NdimageResult<(Array2<T>, Array2<T>)>
where
    T: Float + FromPrimitive + Debug + Clone + Send + Sync + 'static,
{
    let count = (image.len_of(axis) + wavelet.length()? - 1) / 2;
    let mut shape = image.raw_dim();
    shape[axis.index()] = count;
    let (mut low, mut high) = (Array2::zeros(shape), Array2::zeros(shape));
    for ((lane, mut low), mut high) in image
        .lanes(axis)
        .into_iter()
        .zip(low.lanes_mut(axis))
        .zip(high.lanes_mut(axis))
    {
        let (approximation, detail) = dwt_1d(&lane, wavelet, mode)?;
        low.assign(&approximation);
        high.assign(&detail);
    }
    Ok((low, high))
}

/// The inverse of `dwt_axis`
fn idwt_axis<T>(
    low: &ArrayView2<T>,
    high: &ArrayView2<T>,
    axis: Axis,
    wavelet: &WaveletFilter<T>,
) -> NdimageResult<Array2<T>>
where
    T: Float + FromPrimitive + Debug + Clone + Send + Sync + 'static,
{
    let mut shape = low.raw_dim();
    shape[axis.index()] = (2 * low.len_of(axis) + 2).saturating_sub(wavelet.length()?);
    let mut result = Array2::zeros(shape);
    for ((low, high), mut lane) in low
        .lanes(axis)
        .into_iter()
        .zip(high.lanes(axis))
        .zip(result.lanes_mut(axis))
    {
        lane.assign(&idwt_1d(&low, &high, wavelet)?);
    }
    Ok(result)
}

/// 2D Discrete Wavelet Transform
///
/// Returns `(ll, lh, hl, hh)`: the first letter tells the band along the rows (axis 1), the
/// second one the band along the columns (axis 0). The sizes are those of [`dwt_1d`].
pub fn dwt_2d<T>(
    image: &ArrayView2<T>,
    wavelet: &WaveletFilter<T>,
    mode: BorderMode,
) -> NdimageResult<(Array2<T>, Array2<T>, Array2<T>, Array2<T>)>
where
    T: Float + FromPrimitive + Debug + Clone + Send + Sync + 'static,
{
    let (height, width) = image.dim();

    if height < 2 || width < 2 {
        return Err(NdimageError::InvalidInput(
            "Image must be at least 2x2 pixels".into(),
        ));
    }

    let (low, high) = dwt_axis(image, Axis(1), wavelet, mode)?;
    let (ll, lh) = dwt_axis(&low.view(), Axis(0), wavelet, mode)?;
    let (hl, hh) = dwt_axis(&high.view(), Axis(0), wavelet, mode)?;
    Ok((ll, lh, hl, hh))
}

/// 2D Inverse Discrete Wavelet Transform
///
/// An axis of odd length comes back with one sample more, see [`idwt_1d`].
pub fn idwt_2d<T>(
    ll: &ArrayView2<T>,
    lh: &ArrayView2<T>,
    hl: &ArrayView2<T>,
    hh: &ArrayView2<T>,
    wavelet: &WaveletFilter<T>,
) -> NdimageResult<Array2<T>>
where
    T: Float + FromPrimitive + Debug + Clone + Send + Sync + 'static,
{
    if [lh, hl, hh].iter().any(|band| band.dim() != ll.dim()) {
        return Err(NdimageError::InvalidInput(
            "All wavelet coefficient arrays must have the same dimensions".into(),
        ));
    }

    let low = idwt_axis(ll, lh, Axis(0), wavelet)?;
    let high = idwt_axis(hl, hh, Axis(0), wavelet)?;
    idwt_axis(&low.view(), &high.view(), Axis(1), wavelet)
}

/// Multi-level wavelet decomposition
///
/// Performs a multi-level discrete wavelet transform, producing a pyramid
/// of coefficients at different scales and orientations.
pub fn wavelet_decompose<T>(
    image: &ArrayView2<T>,
    wavelet: &WaveletFilter<T>,
    levels: usize,
    mode: BorderMode,
) -> NdimageResult<WaveletDecomposition<T>>
where
    T: Float + FromPrimitive + Debug + Clone + Send + Sync + 'static,
{
    let mut decomposition = WaveletDecomposition::new();
    let mut current = image.to_owned();

    for _level in 0..levels {
        let (height, width) = current.dim();

        // Check minimum size constraint
        if height < 4 || width < 4 {
            break;
        }

        // Perform 2D DWT
        let (ll, lh, hl, hh) = dwt_2d(&current.view(), wavelet, mode)?;

        // Store detail coefficients
        decomposition.add_level(WaveletLevel {
            lh: lh.clone(),
            hl: hl.clone(),
            hh: hh.clone(),
        });

        // Continue with approximation coefficients
        current = ll;
    }

    // Store final approximation
    decomposition.approximation = Some(current);

    Ok(decomposition)
}

/// Multi-level wavelet reconstruction
///
/// Reconstructs an image from its multi-level wavelet decomposition. An axis that was of odd
/// length has one sample more in the result, as the decomposition does not hold the length.
pub fn wavelet_reconstruct<T>(
    decomposition: &WaveletDecomposition<T>,
    wavelet: &WaveletFilter<T>,
) -> NdimageResult<Array2<T>>
where
    T: Float + FromPrimitive + Debug + Clone + Send + Sync + 'static,
{
    let mut result = match &decomposition.approximation {
        Some(approx) => approx.clone(),
        None => {
            return Err(NdimageError::InvalidInput(
                "Decomposition must contain approximation coefficients".into(),
            ))
        }
    };

    // Reconstruct from coarsest to finest level
    for level in decomposition.levels.iter().rev() {
        // A level of odd length comes back from the coarser one with a sample too many
        let (height, width) = level.lh.dim();
        if result.nrows() < height || result.ncols() < width {
            return Err(NdimageError::InvalidInput(
                "The levels of the decomposition do not fit each other".into(),
            ));
        }
        let ll = result.slice(s![..height, ..width]);
        result = idwt_2d(
            &ll,
            &level.lh.view(),
            &level.hl.view(),
            &level.hh.view(),
            wavelet,
        )?;
    }

    Ok(result)
}

/// Wavelet-based denoising using soft thresholding
///
/// This function performs denoising using the following steps:
/// 1. Multi-level wavelet decomposition
/// 2. Soft thresholding of detail coefficients
/// 3. Wavelet reconstruction
pub fn wavelet_denoise<T>(
    image: &ArrayView2<T>,
    wavelet: &WaveletFilter<T>,
    threshold: T,
    levels: usize,
    mode: BorderMode,
) -> NdimageResult<Array2<T>>
where
    T: Float + FromPrimitive + Debug + Clone + Send + Sync + 'static,
{
    // Decompose
    let mut decomp = wavelet_decompose(image, wavelet, levels, mode)?;

    // Apply soft thresholding to detail coefficients
    for level in &mut decomp.levels {
        soft_threshold_inplace(&mut level.lh, threshold);
        soft_threshold_inplace(&mut level.hl, threshold);
        soft_threshold_inplace(&mut level.hh, threshold);
    }

    // Reconstruct
    let restored = wavelet_reconstruct(&decomp, wavelet)?;
    let (height, width) = image.dim();
    Ok(restored.slice(s![..height, ..width]).to_owned())
}

/// Wavelet decomposition structure for multi-level analysis
#[derive(Debug, Clone)]
pub struct WaveletDecomposition<T> {
    /// Approximation coefficients at the coarsest level
    pub approximation: Option<Array2<T>>,
    /// Detail coefficients at each level (from finest to coarsest)
    pub levels: Vec<WaveletLevel<T>>,
}

impl<T> WaveletDecomposition<T> {
    pub fn new() -> Self {
        Self {
            approximation: None,
            levels: Vec::new(),
        }
    }

    pub fn add_level(&mut self, level: WaveletLevel<T>) {
        self.levels.push(level);
    }
}

/// Detail coefficients for a single wavelet decomposition level
#[derive(Debug, Clone)]
pub struct WaveletLevel<T> {
    /// Horizontal detail (low-high)
    pub lh: Array2<T>,
    /// Vertical detail (high-low)  
    pub hl: Array2<T>,
    /// Diagonal detail (high-high)
    pub hh: Array2<T>,
}

/// Apply soft thresholding to an array in-place
fn soft_threshold_inplace<T>(array: &mut Array2<T>, threshold: T)
where
    T: Float + FromPrimitive + PartialOrd,
{
    for elem in array.iter_mut() {
        let abs_val = elem.abs();
        if abs_val <= threshold {
            *elem = T::zero();
        } else {
            let sign = if *elem >= T::zero() {
                T::one()
            } else {
                -T::one()
            };
            *elem = sign * (abs_val - threshold);
        }
    }
}

/// Advanced stationary wavelet transform (undecimated)
///
/// Unlike the standard DWT, the stationary WT doesn't downsample,
/// preserving translation invariance and producing redundant representations
/// that are often better for denoising and feature detection.
pub fn stationary_wavelet_transform<T>(
    image: &ArrayView2<T>,
    wavelet: &WaveletFilter<T>,
    levels: usize,
    mode: BorderMode,
) -> NdimageResult<StationaryWaveletDecomposition<T>>
where
    T: Float + FromPrimitive + Debug + Clone + Send + Sync + 'static,
{
    wavelet.length()?;
    let mut decomposition = StationaryWaveletDecomposition::new();
    let mut current = image.to_owned();

    for level in 0..levels {
        // Create upsampled filters for this level
        let upsample_factor = 2_usize.pow(level as u32);
        let low_upsampled = upsample_filter(&wavelet.low_dec, upsample_factor);
        let high_upsampled = upsample_filter(&wavelet.high_dec, upsample_factor);

        // Apply separable filtering without downsampling
        let (ll, lh, hl, hh) =
            stationary_dwt_2d(&current.view(), &low_upsampled, &high_upsampled, mode)?;

        decomposition.add_level(StationaryWaveletLevel {
            lh: lh.clone(),
            hl: hl.clone(),
            hh: hh.clone(),
        });

        // Continue with approximation for next level
        current = ll;
    }

    decomposition.approximation = Some(current);
    Ok(decomposition)
}

/// Stationary wavelet decomposition structure
#[derive(Debug, Clone)]
pub struct StationaryWaveletDecomposition<T> {
    pub approximation: Option<Array2<T>>,
    pub levels: Vec<StationaryWaveletLevel<T>>,
}

impl<T> StationaryWaveletDecomposition<T> {
    pub fn new() -> Self {
        Self {
            approximation: None,
            levels: Vec::new(),
        }
    }

    pub fn add_level(&mut self, level: StationaryWaveletLevel<T>) {
        self.levels.push(level);
    }
}

/// Stationary wavelet level (no downsampling)
#[derive(Debug, Clone)]
pub struct StationaryWaveletLevel<T> {
    pub lh: Array2<T>,
    pub hl: Array2<T>,
    pub hh: Array2<T>,
}

/// Upsample a filter by inserting zeros
fn upsample_filter<T>(filter: &[T], factor: usize) -> Vec<T>
where
    T: Float + FromPrimitive + Clone,
{
    let mut upsampled = Vec::with_capacity(filter.len() * factor);

    for &coeff in filter {
        upsampled.push(coeff);
        for _ in 1..factor {
            upsampled.push(T::zero());
        }
    }

    upsampled
}

/// Stationary 2D DWT without downsampling, with the bands of [`dwt_2d`]
fn stationary_dwt_2d<T>(
    image: &ArrayView2<T>,
    low_filter: &[T],
    high_filter: &[T],
    mode: BorderMode,
) -> NdimageResult<(Array2<T>, Array2<T>, Array2<T>, Array2<T>)>
where
    T: Float + FromPrimitive + Debug + Clone + Send + Sync + 'static,
{
    // The sample `i + length / 2 - k` meets the element `k`, so that no level shifts the image
    let filtered = |image: &Array2<T>, filter: &[T], axis: usize| -> NdimageResult<Array2<T>> {
        let reversed: Vec<T> = filter.iter().rev().copied().collect();
        let center = filter.len() - 1 - filter.len() / 2;
        correlate_axis(image, &reversed, center, axis, mode, T::zero())
            .into_dimensionality()
            .map_err(|e| NdimageError::DimensionError(e.to_string()))
    };
    let image = image.to_owned();
    let low = filtered(&image, low_filter, 1)?;
    let high = filtered(&image, high_filter, 1)?;
    Ok((
        filtered(&low, low_filter, 0)?,
        filtered(&low, high_filter, 0)?,
        filtered(&high, low_filter, 0)?,
        filtered(&high, high_filter, 0)?,
    ))
}

#[cfg(test)]
mod tests {
    use super::*;
    use approx::assert_abs_diff_eq;
    use scirs2_core::ndarray::array;

    #[test]
    fn test_haar_coefficients() {
        let haar = WaveletFilter::<f64>::new(WaveletFamily::Haar)
            .expect("Failed to create Haar wavelet filter");
        let sqrt2_inv = 1.0 / std::f64::consts::SQRT_2;

        assert_abs_diff_eq!(haar.low_dec[0], sqrt2_inv, epsilon = 1e-10);
        assert_abs_diff_eq!(haar.low_dec[1], sqrt2_inv, epsilon = 1e-10);
        assert_abs_diff_eq!(haar.high_dec[0], -sqrt2_inv, epsilon = 1e-10);
        assert_abs_diff_eq!(haar.high_dec[1], sqrt2_inv, epsilon = 1e-10);
    }

    #[test]
    fn test_dwt_1d() {
        let signal = array![1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0];
        let haar =
            WaveletFilter::new(WaveletFamily::Haar).expect("Failed to create Haar wavelet filter");

        let (low, high) =
            dwt_1d(&signal.view(), &haar, BorderMode::Nearest).expect("Failed to perform 1D DWT");

        // Check that the result has the expected length
        assert_eq!(low.len(), 4);
        assert_eq!(high.len(), 4);

        // The low-pass should contain the averages
        // The high-pass should contain the differences
        assert!(low.iter().all(|&x| x.is_finite()));
        assert!(high.iter().all(|&x| x.is_finite()));
    }

    const MODES: [BorderMode; 5] = [
        BorderMode::Reflect,
        BorderMode::Mirror,
        BorderMode::Wrap,
        BorderMode::Nearest,
        BorderMode::Constant,
    ];

    fn all_families() -> Vec<WaveletFamily> {
        let splines = BIORTHOGONAL
            .iter()
            .map(|pair| WaveletFamily::Biorthogonal(pair.0, pair.1));
        (1..=15)
            .map(WaveletFamily::Daubechies)
            .chain([2, 4, 6, 8, 10].map(WaveletFamily::Coiflets))
            .chain(splines)
            .chain([WaveletFamily::Haar])
            .collect()
    }

    /// Any numbers without a pattern
    fn sample(i: usize, j: usize) -> f64 {
        ((i * i * 37 + i * j * 11 + j * 29) % 101) as f64 / 7.0 - 3.0
    }

    /// Reference: numpy.pad and numpy.convolve with the filters of db2
    #[test]
    fn test_dwt_1d_against_the_definition() {
        let signal = array![3.0, 1.0, -2.0, 4.0, 0.0, 5.0, 7.0];
        let db2 = WaveletFilter::new(WaveletFamily::Daubechies(2)).expect("db2");
        let expected = [
            [
                [3.53553391, 0.09473435, 3.57020908, 10.35707386, 4.84572194],
                [1.22474487, -0.68172279, 3.66494343, 1.70770778, 1.35415439],
            ],
            [
                [3.47547474, 0.09473435, 3.57020908, 9.39114803, 2.14670433],
                [1.000601, -0.68172279, 3.66494343, 1.96652683, 0.28420304],
            ],
            [
                [3.91447129, 0.09473435, 3.57020908, 8.42522221, -0.36284458],
                [2.63895843, -0.68172279, 3.66494343, 2.22534587, -0.8365163],
            ],
            [
                [3.27671486, 0.09473435, 3.57020908, 10.3570739, 9.89949494],
                [0.258819045, -0.68172279, 3.66494343, 1.70770778, 0.0],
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
            let (a, d) = dwt_1d(&signal.view(), &db2, mode).expect("dwt_1d");
            assert_abs_diff_eq!(a, Array1::from_vec(low.to_vec()), epsilon = 1e-7);
            assert_abs_diff_eq!(d, Array1::from_vec(high.to_vec()), epsilon = 1e-7);
        }
    }

    #[test]
    fn test_idwt_1d_inverts_dwt_1d() {
        for family in all_families() {
            let wavelet = WaveletFilter::<f64>::new(family).expect("filters");
            for n in 2..40 {
                let signal = Array1::from_shape_fn(n, |i| sample(i, 1));
                for mode in MODES {
                    let (low, high) = dwt_1d(&signal.view(), &wavelet, mode).expect("dwt_1d");
                    assert_eq!(low.len(), (n + wavelet.low_dec.len() - 1) / 2);
                    let restored = idwt_1d(&low.view(), &high.view(), &wavelet).expect("idwt_1d");
                    assert_eq!(restored.len(), n + n % 2);
                    let error = (&restored.slice(s![..n]) - &signal).mapv(f64::abs).sum();
                    assert!(error < 1e-10, "{family:?} {mode:?} {n}: {error}");
                }
            }
        }
    }

    #[test]
    fn test_dwt_in_single_precision() {
        let wavelet = WaveletFilter::<f32>::new(WaveletFamily::Biorthogonal(4, 4)).expect("bior");
        let signal = Array1::from_shape_fn(20, |i| sample(i, 0) as f32);
        let (low, high) = dwt_1d(&signal.view(), &wavelet, BorderMode::Mirror).expect("dwt_1d");
        let restored = idwt_1d(&low.view(), &high.view(), &wavelet).expect("idwt_1d");
        assert_abs_diff_eq!(restored, signal, epsilon = 1e-4);
    }

    /// Reference as in the test of `dwt_1d`, along axis 1 and then along axis 0
    #[test]
    fn test_dwt_2d_names_of_the_bands() {
        let image = Array2::from_shape_fn((5, 6), |(i, j)| ((i * i + 3 * j) % 7) as f64);
        let db2 = WaveletFilter::new(WaveletFamily::Daubechies(2)).expect("db2");
        let (ll, lh, hl, hh) = dwt_2d(&image.view(), &db2, BorderMode::Reflect).expect("dwt_2d");
        for (band, row) in [
            (
                ll,
                [
                    5.84479128115,
                    5.478765877365,
                    6.220993649054,
                    7.149519052838,
                ],
            ),
            (
                lh,
                [
                    0.103765877365,
                    -2.92732303588,
                    2.056810333988,
                    0.424038105677,
                ],
            ),
            (
                hl,
                [
                    0.987740473581,
                    -1.195272228311,
                    3.788861141557,
                    2.191987298108,
                ],
            ),
            (
                hh,
                [
                    -0.960816684934,
                    2.070272228311,
                    1.078044456623,
                    -1.515544456623,
                ],
            ),
        ] {
            assert_eq!(band.dim(), (4, 4));
            assert_abs_diff_eq!(band.row(1), Array1::from_vec(row.to_vec()), epsilon = 1e-10);
        }
    }

    #[test]
    fn test_decomposition_is_inverted_for_odd_sizes() {
        for (height, width) in [(16, 16), (17, 30), (23, 9), (5, 33)] {
            let image = Array2::from_shape_fn((height, width), |(i, j)| sample(i, j));
            for family in all_families() {
                let wavelet = WaveletFilter::new(family).expect("filters");
                for mode in MODES {
                    let decomposition =
                        wavelet_decompose(&image.view(), &wavelet, 3, mode).expect("decompose");
                    let restored =
                        wavelet_reconstruct(&decomposition, &wavelet).expect("reconstruct");
                    assert_eq!(restored.dim(), (height + height % 2, width + width % 2));
                    // A threshold of zero leaves everything as it is
                    let denoised =
                        wavelet_denoise(&image.view(), &wavelet, 0.0, 3, mode).expect("denoise");
                    assert_abs_diff_eq!(denoised, image, epsilon = 1e-9);
                    assert_abs_diff_eq!(
                        restored.slice(s![..height, ..width]),
                        image,
                        epsilon = 1e-9
                    );
                }
            }
        }
    }

    #[test]
    fn test_stationary_transform_keeps_the_position() {
        // With a border that wraps, the transform commutes with shifts of the image, and its
        // energy is the factor 4 per level of an orthogonal wavelet times that of the image
        let image = Array2::from_shape_fn((16, 16), |(i, j)| sample(i, j));
        let moved = Array2::from_shape_fn((16, 16), |(i, j)| image[[(i + 13) % 16, (j + 3) % 16]]);
        let wavelet = WaveletFilter::new(WaveletFamily::Daubechies(2)).expect("db2");
        let transform = |image: &Array2<f64>| {
            stationary_wavelet_transform(&image.view(), &wavelet, 2, BorderMode::Wrap)
                .expect("stationary transform")
        };
        let (first, second) = (transform(&image), transform(&moved));
        for (a, b) in first.levels.iter().zip(&second.levels) {
            for (a, b) in [(&a.lh, &b.lh), (&a.hl, &b.hl), (&a.hh, &b.hh)] {
                let expected =
                    Array2::from_shape_fn((16, 16), |(i, j)| a[[(i + 13) % 16, (j + 3) % 16]]);
                assert_abs_diff_eq!(*b, expected, epsilon = 1e-10);
            }
        }
        let energy = |a: &Array2<f64>| a.mapv(|x| x * x).sum();
        let level = &first.levels[0];
        let (ll, ..) = stationary_dwt_2d(
            &image.view(),
            &wavelet.low_dec,
            &wavelet.high_dec,
            BorderMode::Wrap,
        )
        .expect("stationary level");
        assert_abs_diff_eq!(
            energy(&ll) + energy(&level.lh) + energy(&level.hl) + energy(&level.hh),
            4.0 * energy(&image),
            epsilon = 1e-7
        );

        // Columns that alternate have their detail along the rows, in the band that `dwt_2d`
        // calls `hl` as well
        let stripes = Array2::from_shape_fn((16, 16), |(_, j)| (j % 2) as f64);
        let level = &transform(&stripes).levels[0];
        assert!(energy(&level.hl) > 1.0 && energy(&level.lh) < 1e-20);
        let (_, lh, hl, _) = dwt_2d(&stripes.view(), &wavelet, BorderMode::Wrap).expect("dwt_2d");
        assert!(energy(&hl) > 1.0 && energy(&lh) < 1e-20);
    }

    #[test]
    fn test_dwt_2d() {
        let image = array![
            [1.0, 2.0, 3.0, 4.0],
            [5.0, 6.0, 7.0, 8.0],
            [9.0, 10.0, 11.0, 12.0],
            [13.0, 14.0, 15.0, 16.0]
        ];

        let haar =
            WaveletFilter::new(WaveletFamily::Haar).expect("Failed to create Haar wavelet filter");
        let (ll, lh, hl, hh) =
            dwt_2d(&image.view(), &haar, BorderMode::Nearest).expect("Failed to perform 2D DWT");

        // Check dimensions
        assert_eq!(ll.dim(), (2, 2));
        assert_eq!(lh.dim(), (2, 2));
        assert_eq!(hl.dim(), (2, 2));
        assert_eq!(hh.dim(), (2, 2));

        // Check that all values are finite
        assert!(ll.iter().all(|&x| x.is_finite()));
        assert!(lh.iter().all(|&x| x.is_finite()));
        assert!(hl.iter().all(|&x| x.is_finite()));
        assert!(hh.iter().all(|&x| x.is_finite()));
    }

    #[test]
    fn test_wavelet_denoise() {
        let image = array![
            [1.0, 2.0, 3.0, 4.0],
            [5.0, 6.0, 7.0, 8.0],
            [9.0, 10.0, 11.0, 12.0],
            [13.0, 14.0, 15.0, 16.0]
        ];

        let haar_filter =
            WaveletFilter::new(WaveletFamily::Haar).expect("Failed to create Haar wavelet filter");
        let denoised = wavelet_denoise(&image.view(), &haar_filter, 1.0, 3, BorderMode::Nearest)
            .expect("Failed to denoise with wavelet");

        // Check that output has same dimensions as input
        assert_eq!(denoised.dim(), image.dim());

        // Check that all values are finite
        assert!(denoised.iter().all(|&x| x.is_finite()));
    }

    #[test]
    fn test_soft_threshold() {
        let coeffs = array![[-3.0, -1.5, -0.5], [0.5, 1.5, 3.0]];

        let mut thresholded = coeffs.clone();
        soft_threshold_inplace(&mut thresholded, 1.0);

        // Values below threshold should be zero
        assert_eq!(thresholded[[0, 2]], 0.0); // -0.5 -> 0
        assert_eq!(thresholded[[1, 0]], 0.0); // 0.5 -> 0

        // Values above threshold should be reduced
        assert_eq!(thresholded[[0, 0]], -2.0); // -3.0 -> -2.0
        assert_eq!(thresholded[[1, 2]], 2.0); // 3.0 -> 2.0
    }

    #[test]
    fn test_daubechies_coefficients() {
        let db2 = WaveletFilter::<f64>::new(WaveletFamily::Daubechies(2))
            .expect("Failed to create Daubechies-2 wavelet filter");

        // Check that we have 4 coefficients for DB2
        assert_eq!(db2.low_dec.len(), 4);
        assert_eq!(db2.high_dec.len(), 4);

        // Check that coefficients are finite
        assert!(db2.low_dec.iter().all(|&x| x.is_finite()));
        assert!(db2.high_dec.iter().all(|&x| x.is_finite()));
    }
}
