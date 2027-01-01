//! Blocks of output samples that are computed independently of each other
//!
//! The parallel filters split their *output* into blocks, and each block reads what it needs from the
//! whole input. Therefore no block has edges of its own, and the result does not depend on the size
//! or on the number of the blocks.

use crate::error::{SignalError, SignalResult};
use scirs2_core::ndarray::ArrayView2;
use scirs2_core::parallel_ops::{num_threads, parallel_map_result};
use std::ops::Range;

/// Blocks shorter than this are not worth a thread, unless the caller asks for them
const SMALLEST_BLOCK: usize = 1024;

/// Compute `f` for consecutive blocks of `0..n` in parallel and join the results
pub(crate) fn map_blocks<F>(n: usize, block: Option<usize>, f: F) -> SignalResult<Vec<f64>>
where
    F: Fn(Range<usize>) -> SignalResult<Vec<f64>> + Sync + Send,
{
    if n == 0 {
        return Ok(Vec::new());
    }
    let block = block
        .unwrap_or_else(|| n.div_ceil(num_threads().max(1)).max(SMALLEST_BLOCK))
        .max(1);
    if block >= n {
        return f(0..n);
    }
    let blocks: Vec<Range<usize>> = (0..n)
        .step_by(block)
        .map(|start| start..(start + block).min(n))
        .collect();
    Ok(parallel_map_result(&blocks, |range| f(range.clone()))?.concat())
}

/// Sample `i` of the full convolution of `x` and `h`
pub(crate) fn convolution_at(x: &[f64], h: &[f64], i: usize) -> f64 {
    let first = (i + 1).saturating_sub(x.len());
    let last = (i + 1).min(h.len());
    (first..last).map(|j| h[j] * x[i - j]).sum()
}

/// The samples `range` of the full convolution of `x` and `h`, computed in blocks
///
/// Indices behind the end of the full convolution give zeros.
pub(crate) fn convolve_range(
    x: &[f64],
    h: &[f64],
    range: Range<usize>,
    block: Option<usize>,
) -> SignalResult<Vec<f64>> {
    map_blocks(range.len(), block, |part| {
        Ok(part
            .map(|i| convolution_at(x, h, range.start + i))
            .collect())
    })
}

/// The part of a full convolution of the lengths `n` and `m` that belongs to a mode
///
/// `same` has the length of the first input and is centred, as in SciPy.
pub(crate) fn mode_range(n: usize, m: usize, mode: &str) -> SignalResult<Range<usize>> {
    if n == 0 || m == 0 {
        return Err(SignalError::ValueError(
            "The inputs of a convolution cannot be empty".to_string(),
        ));
    }
    match mode {
        "full" => Ok(0..n + m - 1),
        "same" => Ok((m - 1) / 2..(m - 1) / 2 + n),
        "valid" if m <= n => Ok(m - 1..n),
        "valid" => Err(SignalError::ValueError(
            "In 'valid' mode, second input must not be larger than first input".to_string(),
        )),
        _ => Err(SignalError::ValueError(format!("Unknown mode: {mode}"))),
    }
}

/// Row `row`, columns `columns` of the full two-dimensional convolution of `a` and `v`
pub(crate) fn convolution_row(
    a: ArrayView2<f64>,
    v: ArrayView2<f64>,
    row: usize,
    columns: Range<usize>,
) -> Vec<f64> {
    let ((rows_a, columns_a), (rows_v, columns_v)) = (a.dim(), v.dim());
    let mut result = vec![0.0; columns.len()];
    for k in (row + 1).saturating_sub(rows_a)..(row + 1).min(rows_v) {
        for (value, j) in result.iter_mut().zip(columns.clone()) {
            for l in (j + 1).saturating_sub(columns_a)..(j + 1).min(columns_v) {
                *value += a[[row - k, j - l]] * v[[k, l]];
            }
        }
    }
    result
}

/// Continuation of a signal beyond its ends for sliding windows
#[derive(Debug, Clone, Copy, PartialEq)]
pub(crate) enum Edge {
    /// `c b a | a b c | c b a`, "reflect" in `scipy.ndimage`
    Reflect,
    /// `a a a | a b c | c c c`
    Nearest,
}

impl Edge {
    /// Index of the sample that stands for position `i`; `n` must not be 0
    fn index(self, i: isize, n: usize) -> usize {
        let n = n as isize;
        let index = match self {
            Edge::Reflect => {
                let i = i.rem_euclid(2 * n);
                i.min(2 * n - 1 - i)
            }
            Edge::Nearest => i.clamp(0, n - 1),
        };
        index as usize
    }
}

/// Apply `f` to the sorted values of a window that slides over the signal
///
/// The window of sample `i` begins at `i - size / 2`, so windows of an even size have one sample more
/// before than after `i`, as in `scipy.ndimage`.
pub(crate) fn sorted_windows<F>(
    x: &[f64],
    size: usize,
    edge: Edge,
    block: Option<usize>,
    f: F,
) -> SignalResult<Vec<f64>>
where
    F: Fn(&[f64]) -> f64 + Sync + Send,
{
    if size == 0 {
        return Err(SignalError::ValueError(
            "Window size must be positive".to_string(),
        ));
    }
    map_blocks(x.len(), block, |part| {
        let mut window = Vec::with_capacity(size);
        Ok(part
            .map(|i| {
                let start = i as isize - (size / 2) as isize;
                window.clear();
                window.extend((0..size).map(|k| x[edge.index(start + k as isize, x.len())]));
                window.sort_by(f64::total_cmp);
                f(&window)
            })
            .collect())
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn blocks_do_not_change_the_result() {
        let x: Vec<f64> = (0..50).map(|i| (i as f64 * 0.7).sin()).collect();
        let h = [0.5, -0.2, 0.1, 0.3];
        let whole = convolve_range(&x, &h, 0..53, Some(1000)).expect("whole");
        for block in 1..60 {
            let parts = convolve_range(&x, &h, 0..53, Some(block)).expect("parts");
            assert_eq!(whole, parts, "block {block}");
        }
    }

    #[test]
    fn continuation_at_the_ends() {
        let reflect: Vec<usize> = (-7..7).map(|i| Edge::Reflect.index(i, 3)).collect();
        assert_eq!(reflect, [0, 0, 1, 2, 2, 1, 0, 0, 1, 2, 2, 1, 0, 0]);
        let nearest: Vec<usize> = (-2..5).map(|i| Edge::Nearest.index(i, 3)).collect();
        assert_eq!(nearest, [0, 0, 0, 1, 2, 2, 2]);
    }
}
