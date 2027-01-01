//! Discrete Wavelet Transform (DWT) Implementation
//!
//! Provides 1D, 2D, and N-D discrete wavelet transforms with multiple wavelet families.
//! Implements efficient decomposition and reconstruction with proper boundary handling.

use crate::error::{Result, TransformError};
use coefficients::{BIORTHOGONAL, COIFLETS, DAUBECHIES, SYMLETS};
use scirs2_core::ndarray::{
    Array, Array1, Array2, Array3, ArrayView, ArrayView1, ArrayView2, Axis, Dimension, Slice,
};

mod coefficients;

/// Wavelet types supported by the DWT implementation
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum WaveletType {
    /// Haar wavelet (Daubechies-1)
    Haar,
    /// Daubechies wavelets with the given number of vanishing moments (1 to 10)
    Daubechies(usize),
    /// Symlet wavelets with 2 to 8 vanishing moments
    Symlet(usize),
    /// Coiflet wavelets of the orders 1 to 5
    Coiflet(usize),
    /// Biorthogonal spline wavelets: orders of the reconstruction and of the decomposition
    Biorthogonal(usize, usize),
}
/// Boundary extension modes for DWT
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum BoundaryMode {
    /// Zero padding
    Zero,
    /// Constant padding (edge values)
    Constant,
    /// Symmetric padding, which repeats the edge: `c b a | a b c | c b a`
    Symmetric,
    /// Periodic padding
    Periodic,
    /// Reflect padding, which does not repeat the edge: `c b | a b c | b a`
    Reflect,
}
/// Wavelet filter coefficients
#[derive(Debug, Clone)]
pub struct WaveletFilters {
    /// Low-pass decomposition filter
    pub dec_lo: Vec<f64>,
    /// High-pass decomposition filter
    pub dec_hi: Vec<f64>,
    /// Low-pass reconstruction filter
    pub rec_lo: Vec<f64>,
    /// High-pass reconstruction filter
    pub rec_hi: Vec<f64>,
}
impl WaveletFilters {
    /// Get filter coefficients for a specific wavelet type
    pub fn from_wavelet(wavelet: WaveletType) -> Result<Self> {
        match wavelet {
            WaveletType::Haar => Self::haar(),
            WaveletType::Daubechies(n) => Self::daubechies(n),
            WaveletType::Symlet(n) => Self::symlet(n),
            WaveletType::Coiflet(n) => Self::coiflet(n),
            WaveletType::Biorthogonal(p, q) => Self::biorthogonal(p, q),
        }
    }
    /// Haar wavelet filters
    fn haar() -> Result<Self> {
        let norm = std::f64::consts::FRAC_1_SQRT_2;
        Ok(WaveletFilters {
            dec_lo: vec![norm, norm],
            dec_hi: vec![-norm, norm],
            rec_lo: vec![norm, norm],
            rec_hi: vec![norm, -norm],
        })
    }

    /// Daubechies wavelet filters
    fn daubechies(n: usize) -> Result<Self> {
        match n {
            1 => Self::haar(),
            2..=10 => Ok(Self::orthogonal(DAUBECHIES[n - 1])),
            _ => Err(TransformError::InvalidInput(format!(
                "Daubechies-{n} not implemented (supported: 1-10)"
            ))),
        }
    }

    /// Symlet wavelet filters
    fn symlet(n: usize) -> Result<Self> {
        match n {
            2..=8 => Ok(Self::orthogonal(SYMLETS[n - 2])),
            _ => Err(TransformError::InvalidInput(format!(
                "Symlet-{n} not implemented (supported: 2-8)"
            ))),
        }
    }

    /// Coiflet wavelet filters
    fn coiflet(n: usize) -> Result<Self> {
        match n {
            1..=5 => Ok(Self::orthogonal(COIFLETS[n - 1])),
            _ => Err(TransformError::InvalidInput(format!(
                "Coiflet-{n} not implemented (supported: 1-5)"
            ))),
        }
    }

    /// Filters of an orthogonal wavelet from its low pass: the high pass is the alternating
    /// flip, the filters of the reconstruction are those of the decomposition in reverse order
    fn orthogonal(dec_lo: &[f64]) -> Self {
        let dec_hi = alternating(dec_lo.iter().rev(), 1.0);
        WaveletFilters {
            dec_lo: dec_lo.to_vec(),
            rec_lo: dec_lo.iter().rev().copied().collect(),
            rec_hi: dec_hi.iter().rev().copied().collect(),
            dec_hi,
        }
    }

    /// Biorthogonal wavelet filters; `p` is the order of the reconstruction, `q` that of the
    /// decomposition
    fn biorthogonal(p: usize, q: usize) -> Result<Self> {
        let entry = BIORTHOGONAL.iter().find(|pair| (pair.0, pair.1) == (p, q));
        let Some(&(_, _, dec_lo, rec_lo)) = entry else {
            let known: Vec<String> = BIORTHOGONAL
                .iter()
                .map(|pair| format!("{}.{}", pair.0, pair.1))
                .collect();
            return Err(TransformError::InvalidInput(format!(
                "Biorthogonal {p}.{q} not implemented (supported: {})",
                known.join(", ")
            )));
        };
        // All filters get one even length. Zeros in front put the centre of the product of the
        // two low passes at the position `length - 1`, the delay that the reconstruction removes.
        let length = dec_lo.len().max(rec_lo.len()).next_multiple_of(2);
        let front = (length - dec_lo.len()).div_ceil(2);
        let padded = |filter: &[f64], front: usize| {
            let mut result = vec![0.0; length];
            result[front..front + filter.len()].copy_from_slice(filter);
            result
        };
        let behind = length - (dec_lo.len() + rec_lo.len()) / 2 - front;
        let (dec_lo, rec_lo) = (padded(dec_lo, front), padded(rec_lo, behind));
        Ok(WaveletFilters {
            dec_hi: alternating(rec_lo.iter(), 1.0),
            rec_hi: alternating(dec_lo.iter(), -1.0),
            dec_lo,
            rec_lo,
        })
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

impl BoundaryMode {
    /// The sample of a signal of `n` samples that stands at position `i`, which may lie outside
    fn source_index(self, i: isize, n: usize) -> Option<usize> {
        let n = n as isize;
        let source = match self {
            _ if (0..n).contains(&i) => i,
            BoundaryMode::Zero => return None,
            BoundaryMode::Constant => i.clamp(0, n - 1),
            BoundaryMode::Periodic => i.rem_euclid(n),
            BoundaryMode::Symmetric => {
                let phase = i.rem_euclid(2 * n);
                phase.min(2 * n - 1 - phase)
            }
            BoundaryMode::Reflect => {
                let period = 2 * (n - 1).max(1);
                let phase = i.rem_euclid(period);
                phase.min(period - phase).min(n - 1)
            }
        };
        Some(source as usize)
    }
}

/// The number of levels after which the signal is no longer than its own extension
fn deepest_level(signal_len: usize, filter_len: usize) -> usize {
    let ratio = signal_len / (filter_len - 1).max(1);
    ratio.checked_ilog2().unwrap_or(0) as usize
}

/// A coarser level comes back with one sample too many if the finer one is of odd length
fn fit<D: Dimension>(approx: &Array<f64, D>, shape: &[usize]) -> Result<Array<f64, D>> {
    let fits = approx
        .shape()
        .iter()
        .zip(shape)
        .all(|(&found, &wanted)| found == wanted || found == wanted + 1);
    if !fits {
        return Err(TransformError::InvalidInput(format!(
            "An approximation of the shape {:?} does not belong to details of the shape {shape:?}",
            approx.shape()
        )));
    }
    let mut approx = approx.view();
    for (axis, &n) in shape.iter().enumerate() {
        approx.slice_axis_inplace(Axis(axis), Slice::from(..n));
    }
    Ok(approx.to_owned())
}

/// 1D Discrete Wavelet Transform
#[derive(Debug, Clone)]
pub struct DWT {
    wavelet: WaveletType,
    filters: WaveletFilters,
    boundary: BoundaryMode,
    level: Option<usize>,
}
impl DWT {
    /// Create a new DWT instance
    pub fn new(wavelet: WaveletType) -> Result<Self> {
        let filters = WaveletFilters::from_wavelet(wavelet)?;
        Ok(DWT {
            wavelet,
            filters,
            boundary: BoundaryMode::Symmetric,
            level: None,
        })
    }
    /// Set the boundary mode
    pub fn with_boundary(mut self, boundary: BoundaryMode) -> Self {
        self.boundary = boundary;
        self
    }
    /// Set the decomposition level
    pub fn with_level(mut self, level: usize) -> Self {
        self.level = Some(level);
        self
    }
    /// Perform single-level decomposition
    ///
    /// The approximation and the detail have `(signal.len() + filter length - 1) / 2` values
    /// each: `approx[i]` is the sum of `dec_lo[k] * signal[2 * i + 1 - k]`, where the boundary
    /// mode provides the samples outside of the signal. [`DWT::reconstruct`] gives the signal
    /// back from them for every boundary mode.
    pub fn decompose(&self, signal: &ArrayView1<f64>) -> Result<(Array1<f64>, Array1<f64>)> {
        let n = signal.len();
        if n < 2 {
            return Err(TransformError::InvalidInput(
                "Signal too short for DWT".to_string(),
            ));
        }
        let length = self.filters.dec_lo.len() as isize;
        let extended: Vec<f64> = (2 - length..n as isize + length - 1)
            .map(|i| self.boundary.source_index(i, n).map_or(0.0, |i| signal[i]))
            .collect();
        let count = (n + self.filters.dec_lo.len() - 1) / 2;
        let filtered = |filter: &[f64]| -> Array1<f64> {
            extended
                .windows(filter.len())
                .step_by(2)
                .take(count)
                .map(|window| {
                    let products = window.iter().zip(filter.iter().rev());
                    products.map(|(x, h)| x * h).sum()
                })
                .collect()
        };
        Ok((
            filtered(&self.filters.dec_lo),
            filtered(&self.filters.dec_hi),
        ))
    }

    /// Perform multi-level decomposition
    pub fn wavedec(&self, signal: &ArrayView1<f64>) -> Result<Vec<Array1<f64>>> {
        let max_level = self.max_decomposition_level(signal.len());
        let level = self.level.unwrap_or(max_level).min(max_level);
        let mut coeffs = Vec::with_capacity(level + 1);
        let mut current = signal.to_owned();
        for _ in 0..level {
            let (approx, detail) = self.decompose(&current.view())?;
            coeffs.push(detail);
            current = approx;
        }
        coeffs.push(current);
        coeffs.reverse();
        Ok(coeffs)
    }
    /// Perform single-level reconstruction
    ///
    /// Returns the `2 * approx.len() + 2 - filter length` samples that the coefficients
    /// determine. For a signal of odd length that is one sample more than it had: the
    /// coefficients do not tell the two cases apart.
    pub fn reconstruct(
        &self,
        approx: &ArrayView1<f64>,
        detail: &ArrayView1<f64>,
    ) -> Result<Array1<f64>> {
        if approx.len() != detail.len() {
            return Err(TransformError::InvalidInput(format!(
                "Approximation and detail must have the same length, got {} and {}",
                approx.len(),
                detail.len()
            )));
        }
        let length = self.filters.rec_lo.len();
        if 2 * approx.len() < length {
            return Err(TransformError::InvalidInput(format!(
                "A filter of {length} elements needs at least {} coefficients, got {}",
                length / 2,
                approx.len()
            )));
        }
        let mut sum = vec![0.0; 2 * approx.len() + length];
        for (i, (a, d)) in approx.iter().zip(detail).enumerate() {
            let filters = self.filters.rec_lo.iter().zip(&self.filters.rec_hi);
            for (target, (low, high)) in sum[2 * i..].iter_mut().zip(filters) {
                *target += a * low + d * high;
            }
        }
        // The decomposition and the reconstruction together delay the signal by `length - 2`
        let samples = sum[length - 2..].iter().take(2 * approx.len() + 2 - length);
        Ok(samples.copied().collect())
    }

    /// Perform multi-level reconstruction
    ///
    /// A signal of odd length comes back with one sample more, see [`DWT::reconstruct`].
    pub fn waverec(&self, coeffs: &[Array1<f64>]) -> Result<Array1<f64>> {
        let Some((approx, details)) = coeffs.split_first() else {
            return Err(TransformError::InvalidInput(
                "No coefficients provided for reconstruction".to_string(),
            ));
        };
        let mut current = approx.clone();
        for detail in details {
            let approx = fit(&current, detail.shape())?;
            current = self.reconstruct(&approx.view(), &detail.view())?;
        }
        Ok(current)
    }

    fn max_decomposition_level(&self, signal_len: usize) -> usize {
        deepest_level(signal_len, self.filters.dec_lo.len())
    }

    /// Decompose all lanes along an axis
    fn decompose_axis<D: Dimension>(
        &self,
        array: &ArrayView<f64, D>,
        axis: usize,
    ) -> Result<(Array<f64, D>, Array<f64, D>)> {
        let axis = Axis(axis);
        let mut shape = array.raw_dim();
        shape[axis.index()] = (array.len_of(axis) + self.filters.dec_lo.len() - 1) / 2;
        let (mut low, mut high) = (Array::zeros(shape.clone()), Array::zeros(shape));
        let targets = low.lanes_mut(axis).into_iter().zip(high.lanes_mut(axis));
        for (lane, (mut low, mut high)) in array.lanes(axis).into_iter().zip(targets) {
            let (approx, detail) = self.decompose(&lane)?;
            low.assign(&approx);
            high.assign(&detail);
        }
        Ok((low, high))
    }

    /// The inverse of `decompose_axis`
    fn reconstruct_axis<D: Dimension>(
        &self,
        low: &ArrayView<f64, D>,
        high: &ArrayView<f64, D>,
        axis: usize,
    ) -> Result<Array<f64, D>> {
        if low.shape() != high.shape() {
            return Err(TransformError::InvalidInput(
                "All subbands must have the same shape".to_string(),
            ));
        }
        let axis = Axis(axis);
        let mut shape = low.raw_dim();
        shape[axis.index()] = (2 * low.len_of(axis) + 2).saturating_sub(self.filters.rec_lo.len());
        let mut result = Array::zeros(shape);
        let bands = low.lanes(axis).into_iter().zip(high.lanes(axis));
        for ((low, high), mut lane) in bands.zip(result.lanes_mut(axis)) {
            lane.assign(&self.reconstruct(&low, &high)?);
        }
        Ok(result)
    }
}
/// 2D Discrete Wavelet Transform
#[derive(Debug, Clone)]
pub struct DWT2D {
    wavelet: WaveletType,
    filters: WaveletFilters,
    boundary: BoundaryMode,
    level: Option<usize>,
}
impl DWT2D {
    /// Create a new DWT2D instance
    pub fn new(wavelet: WaveletType) -> Result<Self> {
        let filters = WaveletFilters::from_wavelet(wavelet)?;
        Ok(DWT2D {
            wavelet,
            filters,
            boundary: BoundaryMode::Symmetric,
            level: None,
        })
    }
    /// Set the boundary mode
    pub fn with_boundary(mut self, boundary: BoundaryMode) -> Self {
        self.boundary = boundary;
        self
    }
    /// Set the decomposition level
    pub fn with_level(mut self, level: usize) -> Self {
        self.level = Some(level);
        self
    }
    /// Perform single-level 2D decomposition
    pub fn decompose2(&self, image: &ArrayView2<f64>) -> Result<Dwt2dCoeffs> {
        let (rows, cols) = image.dim();
        if rows < 2 || cols < 2 {
            return Err(TransformError::InvalidInput(
                "Image too small for 2D DWT".to_string(),
            ));
        }
        let dwt1d = self.along_one_axis();
        let (low, high) = dwt1d.decompose_axis(image, 1)?;
        let (ll, lh) = dwt1d.decompose_axis(&low.view(), 0)?;
        let (hl, hh) = dwt1d.decompose_axis(&high.view(), 0)?;
        Ok(Dwt2dCoeffs { ll, lh, hl, hh })
    }

    /// Perform single-level 2D reconstruction, the inverse of [`DWT2D::decompose2`]
    ///
    /// An axis of odd length comes back with one sample more, see [`DWT::reconstruct`].
    pub fn reconstruct2(&self, coeffs: &Dwt2dCoeffs) -> Result<Array2<f64>> {
        let dwt1d = self.along_one_axis();
        let low = dwt1d.reconstruct_axis(&coeffs.ll.view(), &coeffs.lh.view(), 0)?;
        let high = dwt1d.reconstruct_axis(&coeffs.hl.view(), &coeffs.hh.view(), 0)?;
        dwt1d.reconstruct_axis(&low.view(), &high.view(), 1)
    }

    fn along_one_axis(&self) -> DWT {
        DWT {
            wavelet: self.wavelet,
            filters: self.filters.clone(),
            boundary: self.boundary,
            level: None,
        }
    }

    /// Perform multi-level 2D decomposition
    pub fn wavedec2(&self, image: &ArrayView2<f64>) -> Result<Vec<Dwt2dCoeffs>> {
        let max_level = self.max_decomposition_level_2d(image.dim());
        let level = self.level.unwrap_or(max_level).min(max_level);
        let mut coeffs = Vec::with_capacity(level);
        let mut current = image.to_owned();
        for _ in 0..level {
            let dwt2d_coeffs = self.decompose2(&current.view())?;
            current = dwt2d_coeffs.ll.clone();
            coeffs.push(dwt2d_coeffs);
        }
        Ok(coeffs)
    }

    /// Perform multi-level 2D reconstruction, the inverse of [`DWT2D::wavedec2`]
    ///
    /// Of the approximations only the coarsest one is used, that of the last element; the
    /// others follow from it and the details.
    pub fn waverec2(&self, coeffs: &[Dwt2dCoeffs]) -> Result<Array2<f64>> {
        let Some(coarsest) = coeffs.last() else {
            return Err(TransformError::InvalidInput(
                "No coefficients provided for reconstruction".to_string(),
            ));
        };
        let mut current = coarsest.ll.clone();
        for level in coeffs.iter().rev() {
            current = self.reconstruct2(&Dwt2dCoeffs {
                ll: fit(&current, level.lh.shape())?,
                lh: level.lh.clone(),
                hl: level.hl.clone(),
                hh: level.hh.clone(),
            })?;
        }
        Ok(current)
    }

    fn max_decomposition_level_2d(&self, shape: (usize, usize)) -> usize {
        deepest_level(shape.0.min(shape.1), self.filters.dec_lo.len())
    }
}
/// 2D DWT coefficients (LL, LH, HL, HH)
#[derive(Debug, Clone)]
pub struct Dwt2dCoeffs {
    /// Approximation coefficients (low-low)
    pub ll: Array2<f64>,
    /// Horizontal detail coefficients (low-high)
    pub lh: Array2<f64>,
    /// Vertical detail coefficients (high-low)
    pub hl: Array2<f64>,
    /// Diagonal detail coefficients (high-high)
    pub hh: Array2<f64>,
}
/// 3D DWT coefficients — the 8 subbands produced by one level of separable 3D decomposition.
///
/// Naming convention: each letter indicates the filter applied along axis 0, 1, 2
/// respectively.  `L` = low-pass (approximation), `H` = high-pass (detail).
#[derive(Debug, Clone)]
pub struct Dwt3dCoeffs {
    /// LLL — approximation subband (low along all 3 axes)
    pub lll: Array3<f64>,
    /// LLH — detail along axis 2
    pub llh: Array3<f64>,
    /// LHL — detail along axis 1
    pub lhl: Array3<f64>,
    /// LHH — detail along axes 1 and 2
    pub lhh: Array3<f64>,
    /// HLL — detail along axis 0
    pub hll: Array3<f64>,
    /// HLH — detail along axes 0 and 2
    pub hlh: Array3<f64>,
    /// HHL — detail along axes 0 and 1
    pub hhl: Array3<f64>,
    /// HHH — detail along all 3 axes
    pub hhh: Array3<f64>,
}
/// N-D Discrete Wavelet Transform (supports 3D decomposition)
#[derive(Debug, Clone)]
pub struct DWTN {
    wavelet: WaveletType,
    boundary: BoundaryMode,
    level: Option<usize>,
}
impl DWTN {
    /// Create a new DWTN instance
    pub fn new(wavelet: WaveletType) -> Self {
        DWTN {
            wavelet,
            boundary: BoundaryMode::Symmetric,
            level: None,
        }
    }
    /// Set the boundary mode
    pub fn with_boundary(mut self, boundary: BoundaryMode) -> Self {
        self.boundary = boundary;
        self
    }
    /// Set the decomposition level
    pub fn with_level(mut self, level: usize) -> Self {
        self.level = Some(level);
        self
    }
    /// Perform single-level 3D DWT decomposition using separable filtering.
    ///
    /// The separable 3D DWT applies 1-D DWT independently along each of the three
    /// axes in sequence, producing 8 subbands (LLL through HHH).
    ///
    /// # Steps
    /// 1. Apply 1-D DWT along axis 0 → `Lo_x` and `Hi_x` halves.
    /// 2. For each of the 2 halves, apply 1-D DWT along axis 1 → 4 quarters.
    /// 3. For each of the 4 quarters, apply 1-D DWT along axis 2 → 8 subbands.
    pub fn decompose3(&self, volume: &Array3<f64>) -> Result<Dwt3dCoeffs> {
        let (d0, d1, d2) = volume.dim();
        if d0 < 2 || d1 < 2 || d2 < 2 {
            return Err(TransformError::InvalidInput(
                "Volume too small for 3D DWT: all dimensions must be >= 2".to_string(),
            ));
        }
        let dwt1d = DWT::new(self.wavelet)?.with_boundary(self.boundary);
        let (l, h) = dwt1d.decompose_axis(&volume.view(), 0)?;
        let (ll, lh) = dwt1d.decompose_axis(&l.view(), 1)?;
        let (hl, hh) = dwt1d.decompose_axis(&h.view(), 1)?;
        let (lll, llh) = dwt1d.decompose_axis(&ll.view(), 2)?;
        let (lhl, lhh) = dwt1d.decompose_axis(&lh.view(), 2)?;
        let (hll, hlh) = dwt1d.decompose_axis(&hl.view(), 2)?;
        let (hhl, hhh) = dwt1d.decompose_axis(&hh.view(), 2)?;
        Ok(Dwt3dCoeffs {
            lll,
            llh,
            lhl,
            lhh,
            hll,
            hlh,
            hhl,
            hhh,
        })
    }

    /// Perform single-level 3D reconstruction, the inverse of [`DWTN::decompose3`]
    ///
    /// An axis of odd length comes back with one sample more, see [`DWT::reconstruct`].
    pub fn reconstruct3(&self, coeffs: &Dwt3dCoeffs) -> Result<Array3<f64>> {
        let dwt1d = DWT::new(self.wavelet)?.with_boundary(self.boundary);
        let merged = |low: &Array3<f64>, high: &Array3<f64>, axis: usize| {
            dwt1d.reconstruct_axis(&low.view(), &high.view(), axis)
        };
        let ll = merged(&coeffs.lll, &coeffs.llh, 2)?;
        let lh = merged(&coeffs.lhl, &coeffs.lhh, 2)?;
        let hl = merged(&coeffs.hll, &coeffs.hlh, 2)?;
        let hh = merged(&coeffs.hhl, &coeffs.hhh, 2)?;
        merged(&merged(&ll, &lh, 1)?, &merged(&hl, &hh, 1)?, 0)
    }
}

#[cfg(test)]
mod tests;
