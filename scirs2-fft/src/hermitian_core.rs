//! Transforms between real data and one half of a Hermitian spectrum
//!
//! `rfft*`, `irfft*`, `hfft*` and `ihfft*` are all combinations of three
//! passes over single axes: complex to complex, real to complex, and complex
//! to real. None of the passes here is normalized; the callers give a factor.

use crate::error::{FFTError, FFTResult};
use crate::fft::fft;
use crate::hfft::{try_as_complex, HfftNorm};
use scirs2_core::ndarray::{ArrayD, ArrayViewD, Axis, Zip};
use scirs2_core::numeric::{Complex64, NumCast, Zero};
use std::fmt::Debug;

/// Sign of the exponent in a transform
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum Sign {
    Minus,
    Plus,
}

/// The transformed axes with their lengths, the Hermitian axis last
pub(crate) struct Plan {
    pub(crate) axes: Vec<(usize, usize)>,
}

impl Plan {
    /// `shape` has one length per transformed axis, in the order of `axes`, or
    /// one per axis of the array. `default_last` gives the length of the
    /// Hermitian axis without `shape`.
    pub(crate) fn new(
        dims: &[usize],
        shape: Option<&[usize]>,
        axes: Option<&[usize]>,
        default_last: impl Fn(usize) -> usize,
    ) -> FFTResult<Self> {
        let axes: Vec<usize> = match (axes, shape) {
            (Some(axes), _) => axes.to_vec(),
            // SciPy transforms the last axes if there are fewer lengths.
            (None, Some(shape)) if shape.len() < dims.len() => {
                (dims.len() - shape.len()..dims.len()).collect()
            }
            _ => (0..dims.len()).collect(),
        };
        if axes.is_empty() {
            return Err(FFTError::ValueError("No axis to transform".to_string()));
        }
        for (i, &axis) in axes.iter().enumerate() {
            if axis >= dims.len() {
                return Err(FFTError::DimensionError(format!(
                    "Axis {axis} is out of bounds for an array with {} dimensions",
                    dims.len()
                )));
            }
            if axes[..i].contains(&axis) {
                return Err(FFTError::ValueError(format!("Axis {axis} is given twice")));
            }
        }
        let lengths: Vec<usize> = match shape {
            Some(shape) if shape.len() == axes.len() => shape.to_vec(),
            Some(shape) if shape.len() == dims.len() => axes.iter().map(|&a| shape[a]).collect(),
            Some(shape) => {
                return Err(FFTError::DimensionError(format!(
                    "Shape has {} lengths, expected one for each of the {} transformed axes",
                    shape.len(),
                    axes.len()
                )))
            }
            None => {
                let mut lengths: Vec<usize> = axes.iter().map(|&a| dims[a]).collect();
                if let Some(last) = lengths.last_mut() {
                    *last = default_last(*last);
                }
                lengths
            }
        };
        if dims.contains(&0) || lengths.contains(&0) {
            return Err(FFTError::ValueError(format!(
                "Invalid number of data points: shape {dims:?}, transformed lengths {lengths:?}"
            )));
        }
        Ok(Self {
            axes: axes.into_iter().zip(lengths).collect(),
        })
    }

    /// Factor for a transform of the kind of `rfft` and `hfft`
    pub(crate) fn forward_scale(&self, norm: Option<&str>) -> FFTResult<f64> {
        HfftNorm::parse(norm)?.forward_scale(self.total())
    }

    /// Factor for a transform of the kind of `irfft` and `ihfft`
    pub(crate) fn inverse_scale(&self, norm: Option<&str>) -> FFTResult<f64> {
        HfftNorm::parse(norm)?.inverse_scale(self.total())
    }

    fn total(&self) -> usize {
        self.axes.iter().map(|a| a.1).product()
    }

    /// All passes complex to complex, times `scale`.
    pub(crate) fn full(
        &self,
        mut x: ArrayD<Complex64>,
        sign: Sign,
        scale: f64,
    ) -> FFTResult<ArrayD<Complex64>> {
        for &(axis, n) in &self.axes {
            x = pass(&x, axis, n, n, sign, |_| ())?;
        }
        x.mapv_inplace(|v| v * scale);
        Ok(x)
    }

    /// Spectrum of real data: of the last axis only the half that determines
    /// the rest.
    pub(crate) fn half_spectrum(
        &self,
        mut x: ArrayD<Complex64>,
        scale: f64,
    ) -> FFTResult<ArrayD<Complex64>> {
        for (i, &(axis, n)) in self.axes.iter().rev().enumerate() {
            let kept = if i == 0 { n / 2 + 1 } else { n };
            x = pass(&x, axis, n, kept, Sign::Minus, |_| ())?;
        }
        x.mapv_inplace(|v| v * scale);
        Ok(x)
    }

    /// Real data from a spectrum of which the last axis holds the first half,
    /// `n/2 + 1` values. Missing values are zero, others are not read.
    pub(crate) fn real(
        &self,
        mut x: ArrayD<Complex64>,
        sign: Sign,
        scale: f64,
    ) -> FFTResult<ArrayD<f64>> {
        let last = self.axes.len() - 1;
        for (i, &(axis, n)) in self.axes.iter().enumerate() {
            x = if i < last {
                pass(&x, axis, n, n, sign, |_| ())?
            } else {
                pass(&x, axis, n, n, sign, complete)?
            };
        }
        Ok(x.mapv(|v| v.re * scale))
    }
}

/// Fills in the second half of a Hermitian sequence from the first one.
fn complete(line: &mut [Complex64]) {
    let n = line.len();
    line[0].im = 0.0;
    if n.is_multiple_of(2) {
        line[n / 2].im = 0.0;
    }
    for k in n / 2 + 1..n {
        line[k] = line[n - k].conj();
    }
}

/// Transforms length `n` along one axis and keeps the first `kept` values.
fn pass(
    x: &ArrayD<Complex64>,
    axis: usize,
    n: usize,
    kept: usize,
    sign: Sign,
    prepare: impl Fn(&mut [Complex64]),
) -> FFTResult<ArrayD<Complex64>> {
    let mut dims = x.shape().to_vec();
    dims[axis] = kept;
    let mut out = ArrayD::zeros(dims);
    let mut line = vec![Complex64::zero(); n];
    let mut failure = None;
    Zip::from(x.lanes(Axis(axis)))
        .and(out.lanes_mut(Axis(axis)))
        .for_each(|from, mut to| {
            line.fill(Complex64::zero());
            for (l, v) in line.iter_mut().zip(from) {
                *l = *v;
            }
            prepare(&mut line);
            if sign == Sign::Plus {
                line.iter_mut().for_each(|v| *v = v.conj());
            }
            match fft(&line, None) {
                Ok(result) => {
                    for (t, v) in to.iter_mut().zip(result) {
                        *t = if sign == Sign::Plus { v.conj() } else { v };
                    }
                }
                Err(e) => failure = Some(e),
            }
        });
    failure.map_or(Ok(out), Err)
}

/// The values as complex numbers
pub(crate) fn to_complex<T>(x: &ArrayViewD<T>) -> FFTResult<ArrayD<Complex64>>
where
    T: NumCast + Copy + Debug + 'static,
{
    let values = x
        .iter()
        .map(|&v| {
            try_as_complex(v)
                .or_else(|| NumCast::from(v).map(|re: f64| Complex64::new(re, 0.0)))
                .ok_or_else(|| FFTError::ValueError(format!("Could not convert {v:?} to f64")))
        })
        .collect::<FFTResult<Vec<_>>>()?;
    ArrayD::from_shape_vec(x.raw_dim(), values).map_err(|e| FFTError::DimensionError(e.to_string()))
}

/// The real parts of the values as complex numbers
pub(crate) fn to_real<T>(x: &ArrayViewD<T>) -> FFTResult<ArrayD<Complex64>>
where
    T: NumCast + Copy + Debug + 'static,
{
    Ok(to_complex(x)?.mapv(|v| Complex64::new(v.re, 0.0)))
}
