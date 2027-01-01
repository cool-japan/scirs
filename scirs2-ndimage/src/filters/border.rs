//! Index arithmetic for the border modes and the correlation kernels built on it
//!
//! Every filter of this module takes the samples outside of an array from
//! [`BorderMode::source_index`], so that the modes mean the same everywhere.

use scirs2_core::ndarray::{
    Array, ArrayBase, ArrayD, ArrayView, ArrayViewD, Axis, Data, Dimension, IxDyn, Slice,
};
use scirs2_core::numeric::Float;
use scirs2_core::parallel_ops::parallel_map_result;
use scirs2_core::CoreError;

use super::BorderMode;
use crate::error::{NdimageError, NdimageResult};
use crate::BoundaryMode;

impl BorderMode {
    /// Index of the element that stands for position `index` on an axis of length `len`
    ///
    /// `None` means that the constant fill value is to be taken: outside of the axis in
    /// `Constant` mode, and for an axis without elements. The distance from the axis may be
    /// any multiple of its length.
    pub fn source_index(self, index: isize, len: usize) -> Option<usize> {
        if len == 0 {
            return None;
        }
        let n = len as isize;
        if (0..n).contains(&index) {
            return Some(index as usize);
        }
        let inside = match self {
            BorderMode::Constant => return None,
            BorderMode::Nearest => index.clamp(0, n - 1),
            BorderMode::Wrap => index.rem_euclid(n),
            BorderMode::Reflect => {
                let phase = index.rem_euclid(2 * n);
                phase.min(2 * n - 1 - phase)
            }
            BorderMode::Mirror if n == 1 => 0,
            BorderMode::Mirror => {
                let period = 2 * (n - 1);
                let phase = index.rem_euclid(period);
                phase.min(period - phase)
            }
        };
        Some(inside as usize)
    }

    /// Source of every position `-before .. len + after` of an axis
    pub(crate) fn extended_axis(
        self,
        len: usize,
        before: usize,
        after: usize,
    ) -> Vec<Option<usize>> {
        (0..len + before + after)
            .map(|position| self.source_index(position as isize - before as isize, len))
            .collect()
    }
}

impl From<BoundaryMode> for BorderMode {
    fn from(mode: BoundaryMode) -> Self {
        match mode {
            BoundaryMode::Constant => BorderMode::Constant,
            BoundaryMode::Reflect => BorderMode::Reflect,
            BoundaryMode::Mirror => BorderMode::Mirror,
            BoundaryMode::Wrap => BorderMode::Wrap,
            BoundaryMode::Nearest => BorderMode::Nearest,
        }
    }
}

/// Apply a filter that works in pieces to an input whose border wraps
///
/// A piece does not hold the samples of the opposite side, so the input is extended by `reach`
/// samples first. The other modes need no more than the piece at the border itself.
pub(crate) fn with_wrapped_border<T, D>(
    input: &ArrayView<T, D>,
    wraps: bool,
    reach: usize,
    filter: impl Fn(&ArrayView<T, D>) -> NdimageResult<Array<T, D>>,
) -> NdimageResult<Array<T, D>>
where
    T: Float,
    D: Dimension,
{
    if !wraps {
        return filter(input);
    }
    let pad_width = vec![(reach, reach); input.ndim()];
    let typed = |array: ArrayD<T>| {
        array
            .into_dimensionality::<D>()
            .map_err(|e| NdimageError::DimensionError(e.to_string()))
    };
    let extended = typed(extend(input, &pad_width, BorderMode::Wrap, T::zero()))?;
    let mut filtered = filter(&extended.view())?;
    for (axis, &len) in input.shape().iter().enumerate() {
        filtered.slice_axis_inplace(Axis(axis), Slice::from(reach..reach + len));
    }
    Ok(filtered)
}

/// Continue an array on all sides
pub(crate) fn extend<T, S, D>(
    input: &ArrayBase<S, D>,
    pad_width: &[(usize, usize)],
    mode: BorderMode,
    fill: T,
) -> ArrayD<T>
where
    T: Clone,
    S: Data<Elem = T>,
    D: Dimension,
{
    let mut current = input.view().into_dyn().to_owned();
    for (axis, &(before, after)) in pad_width.iter().enumerate() {
        if before == 0 && after == 0 {
            continue;
        }
        let sources = mode.extended_axis(current.len_of(Axis(axis)), before, after);
        let mut shape = current.shape().to_vec();
        shape[axis] = sources.len();
        let mut extended = ArrayD::from_elem(IxDyn(&shape), fill.clone());
        for (mut target, source) in extended.axis_iter_mut(Axis(axis)).zip(sources) {
            if let Some(source) = source {
                target.assign(&current.index_axis(Axis(axis), source));
            }
        }
        current = extended;
    }
    current
}

/// `output[i] = sum over k of weights[k] * input[i + k - center]` along one axis
pub(crate) fn correlate_axis<T, S, D>(
    input: &ArrayBase<S, D>,
    weights: &[T],
    center: usize,
    axis: usize,
    mode: BorderMode,
    fill: T,
) -> ArrayD<T>
where
    T: Float,
    S: Data<Elem = T>,
    D: Dimension,
{
    let input = input.view().into_dyn();
    let mut output = ArrayD::zeros(input.raw_dim());
    let len = input.len_of(Axis(axis));
    if weights.is_empty() || input.is_empty() {
        return output;
    }
    let after = (weights.len() - 1).saturating_sub(center);
    let sources = mode.extended_axis(len, center, after);
    let mut line = vec![fill; sources.len()];
    for (samples, mut target) in input
        .lanes(Axis(axis))
        .into_iter()
        .zip(output.lanes_mut(Axis(axis)))
    {
        for (value, source) in line.iter_mut().zip(&sources) {
            if let Some(source) = *source {
                *value = samples[source];
            }
        }
        for (result, window) in target.iter_mut().zip(line.windows(weights.len())) {
            *result = window
                .iter()
                .zip(weights)
                .fold(T::zero(), |sum, (&x, &w)| sum + x * w);
        }
    }
    output
}

/// Convolution in any number of dimensions with the alignment of `scipy.ndimage.convolve`:
/// the element `n / 2` of a kernel axis of length `n` lies on the sample
pub(crate) fn convolve_all_axes<T, S, D, K, E>(
    input: &ArrayBase<S, D>,
    kernel: &ArrayBase<K, E>,
    mode: BorderMode,
    fill: T,
) -> NdimageResult<ArrayD<T>>
where
    T: Float,
    S: Data<Elem = T>,
    D: Dimension,
    K: Data<Elem = T>,
    E: Dimension,
{
    if kernel.ndim() != input.ndim() {
        return Err(NdimageError::DimensionError(format!(
            "Kernel must have the same rank as the input (got {} expected {})",
            kernel.ndim(),
            input.ndim()
        )));
    }
    if kernel.is_empty() {
        return Err(NdimageError::InvalidInput("Kernel cannot be empty".into()));
    }
    let mut output = ArrayD::zeros(IxDyn(input.shape()));
    if input.is_empty() {
        return Ok(output);
    }

    // The sample x[i + n / 2 - k] meets the element k of the kernel
    let pad_width: Vec<(usize, usize)> = kernel
        .shape()
        .iter()
        .map(|&n| (n - 1 - n / 2, n / 2))
        .collect();
    let extended = extend(input, &pad_width, mode, fill)
        .as_standard_layout()
        .to_owned();
    let strides = extended.strides().to_vec();
    let taps: Vec<(isize, T)> = kernel
        .view()
        .into_dyn()
        .indexed_iter()
        .filter(|(_, &weight)| weight != T::zero())
        .map(|(position, &weight)| {
            let offset = (0..position.ndim())
                .map(|d| (kernel.shape()[d] - 1 - position[d]) as isize * strides[d])
                .sum();
            (offset, weight)
        })
        .collect();
    let samples = extended.as_slice().ok_or_else(|| {
        NdimageError::ComputationError("The extended array is not contiguous".into())
    })?;
    for (position, result) in output.indexed_iter_mut() {
        let corner: isize = (0..position.ndim())
            .map(|d| position[d] as isize * strides[d])
            .sum();
        *result = taps.iter().fold(T::zero(), |sum, &(offset, weight)| {
            sum + samples[(corner + offset) as usize] * weight
        });
    }
    Ok(output)
}

/// One window length for each axis; a single number holds for all axes
pub(crate) fn window_size(size: &[usize], ndim: usize) -> NdimageResult<Vec<usize>> {
    if size.contains(&0) {
        return Err(NdimageError::InvalidInput(
            "Kernel size cannot be zero".into(),
        ));
    }
    match *size {
        [n] => Ok(vec![n; ndim]),
        _ if size.len() == ndim => Ok(size.to_vec()),
        _ => Err(NdimageError::DimensionError(format!(
            "Size must have same length as input dimensions (got {} expected {})",
            size.len(),
            ndim
        ))),
    }
}

/// Samples that a window reaches before and after its position when the element
/// `size / 2 + origin` lies on the position, the convention of `scipy.ndimage`
pub(crate) fn window_reach(
    size: &[usize],
    origin: Option<&[isize]>,
) -> NdimageResult<Vec<(usize, usize)>> {
    if origin.is_some_and(|origin| origin.len() != size.len()) {
        return Err(NdimageError::DimensionError(format!(
            "Origin must have same length as input dimensions (got {} expected {})",
            origin.map_or(0, <[isize]>::len),
            size.len()
        )));
    }
    size.iter()
        .enumerate()
        .map(|(d, &n)| {
            let shift = origin.map_or(0, |origin| origin[d]);
            let center = (n / 2) as isize + shift;
            if center < 0 || center >= n as isize {
                return Err(NdimageError::InvalidInput(format!(
                    "Origin {shift} is out of bounds for a window of size {n}"
                )));
            }
            Ok((center as usize, n - 1 - center as usize))
        })
        .collect()
}

/// Apply `function` to the samples in the window around every element
///
/// `active` names the elements of the window to take, in the order in which the function
/// receives them; without it the window is a full box. The function may reorder its samples.
pub(crate) fn map_windows<T, S, D, F>(
    input: &ArrayBase<S, D>,
    size: &[usize],
    active: Option<ArrayViewD<bool>>,
    reach: &[(usize, usize)],
    mode: BorderMode,
    fill: T,
    function: F,
) -> NdimageResult<ArrayD<T>>
where
    T: Copy + Send + Sync,
    S: Data<Elem = T>,
    D: Dimension,
    F: Fn(&mut [T]) -> T + Sync,
{
    let shape = input.shape();
    if input.is_empty() {
        return ArrayD::from_shape_vec(IxDyn(shape), Vec::new())
            .map_err(|e| NdimageError::DimensionError(e.to_string()));
    }
    let extended = extend(input, reach, mode, fill)
        .as_standard_layout()
        .to_owned();
    let strides: Vec<usize> = extended.strides().iter().map(|&s| s as usize).collect();
    let flat =
        |position: &[usize]| -> usize { position.iter().zip(&strides).map(|(&p, &s)| p * s).sum() };
    let taps: Vec<usize> = scirs2_core::ndarray::indices(IxDyn(size))
        .into_iter()
        .filter(|position| active.as_ref().is_none_or(|mask| mask[position]))
        .map(|position| flat(position.slice()))
        .collect();
    let samples = extended.as_slice().ok_or_else(|| {
        NdimageError::ComputationError("The extended array is not contiguous".into())
    })?;

    // One unit of work is a line along the last axis
    let (lines, line_len) = match shape.split_last() {
        Some((&last, rest)) => (IxDyn(rest), last),
        None => (IxDyn(&[]), 1),
    };
    let starts: Vec<usize> = scirs2_core::ndarray::indices(lines)
        .into_iter()
        .map(|position| flat(position.slice()))
        .collect();
    let filter_line = |&start: &usize| -> Vec<T> {
        let mut window = Vec::with_capacity(taps.len());
        (start..start + line_len)
            .map(|corner| {
                window.clear();
                window.extend(taps.iter().map(|&tap| samples[corner + tap]));
                function(&mut window)
            })
            .collect()
    };
    let values: Vec<T> = if input.len() * taps.len() > 100_000 {
        parallel_map_result(&starts, |start| Ok::<_, CoreError>(filter_line(start)))?.concat()
    } else {
        starts.iter().flat_map(filter_line).collect()
    };
    ArrayD::from_shape_vec(IxDyn(shape), values)
        .map_err(|_| NdimageError::DimensionError("Failed to create the output array".into()))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn continued(mode: BorderMode, len: usize, before: usize, after: usize) -> Vec<usize> {
        mode.extended_axis(len, before, after)
            .into_iter()
            .map(|source| source.expect("no constant mode here"))
            .collect()
    }

    // The reference rows are numpy.pad of [0, 1, 2] with "symmetric", "reflect", "wrap", "edge"
    #[test]
    fn modes_continue_far_beyond_the_array() {
        assert_eq!(
            continued(BorderMode::Reflect, 3, 7, 7),
            [0, 0, 1, 2, 2, 1, 0, 0, 1, 2, 2, 1, 0, 0, 1, 2, 2]
        );
        assert_eq!(
            continued(BorderMode::Mirror, 3, 7, 7),
            [1, 2, 1, 0, 1, 2, 1, 0, 1, 2, 1, 0, 1, 2, 1, 0, 1]
        );
        assert_eq!(
            continued(BorderMode::Wrap, 3, 4, 4),
            [2, 0, 1, 2, 0, 1, 2, 0, 1, 2, 0]
        );
        assert_eq!(
            continued(BorderMode::Nearest, 3, 2, 2),
            [0, 0, 0, 1, 2, 2, 2]
        );
        assert_eq!(continued(BorderMode::Mirror, 1, 2, 2), [0; 5]);
        assert_eq!(continued(BorderMode::Reflect, 1, 2, 2), [0; 5]);
        assert_eq!(BorderMode::Constant.source_index(-1, 3), None);
        assert_eq!(BorderMode::Wrap.source_index(0, 0), None);
    }
}
