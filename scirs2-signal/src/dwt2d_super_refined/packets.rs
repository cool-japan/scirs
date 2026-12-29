//! Periodised wavelet packets of an image, stored in an array of its size
//!
//! The plane `level` of the coefficients holds the packets after `level + 1` splits. Each split turns a
//! block into four: low-low, high along the rows, high along the columns, and high along both, at the
//! top left, top right, bottom left and bottom right. An axis of `n` values gives `n / 2` low and
//! `n / 2` high values; the last value of an odd axis is passed on with the low ones. The transform is
//! exact for every size, and it keeps the energy for orthogonal wavelets.

use super::types::DecompositionTree;
use crate::dwt::WaveletFilters;
use crate::error::{SignalError, SignalResult};
use scirs2_core::ndarray::{s, Array2, Array3, ArrayView2};
use scirs2_core::parallel_ops::*;

/// Number of splits for an image: blocks with an axis below `min_size` are not split again
pub(crate) fn split_depth(shape: (usize, usize), max_levels: usize, min_size: usize) -> usize {
    let mut side = shape.0.min(shape.1).div_ceil(2);
    let mut depth = max_levels.min(1);
    while depth < max_levels && side >= min_size.max(2) {
        side = side.div_ceil(2);
        depth += 1;
    }
    depth
}

/// Start and length of the blocks of an axis after `level` splits
fn segments(n: usize, level: usize) -> Vec<(usize, usize)> {
    let mut result = vec![(0, n)];
    for _ in 0..level {
        result = result
            .into_iter()
            .flat_map(|(start, length)| {
                let low = length.div_ceil(2);
                [(start, low), (start + low, length - low)]
            })
            .collect();
    }
    result
}

/// Rows and columns of the packet `index` after `level` splits, as start and length
///
/// The digits of `index` in base 4 tell the band of each split, that of the first split first.
fn block(
    shape: (usize, usize),
    level: usize,
    index: usize,
) -> Option<((usize, usize), (usize, usize))> {
    let (mut row, mut col) = (0, 0);
    for split in (0..level).rev() {
        let digit = (index >> (2 * split)) & 3;
        row = 2 * row + (digit >> 1);
        col = 2 * col + (digit & 1);
    }
    if index >> (2 * level) != 0 {
        return None;
    }
    let rows = segments(shape.0, level).get(row).copied()?;
    Some((rows, segments(shape.1, level).get(col).copied()?))
}

/// The packet `index` after `level` splits, `level` from 1 to the number of planes
pub(crate) fn packet(
    coefficients: &Array3<f64>,
    level: usize,
    index: usize,
) -> Option<ArrayView2<'_, f64>> {
    let (planes, height, width) = coefficients.dim();
    let plane = level.checked_sub(1).filter(|plane| *plane < planes)?;
    let ((row, rows), (col, cols)) = block((height, width), level, index)?;
    Some(coefficients.slice(s![plane, row..row + rows, col..col + cols]))
}

fn split_segment(x: &[f64], filters: &WaveletFilters, out: &mut [f64]) {
    let even = x.len() & !1;
    let (low, high) = out.split_at_mut(x.len().div_ceil(2));
    for i in 0..even / 2 {
        let (mut a, mut d) = (0.0, 0.0);
        for (k, (h, g)) in filters.dec_lo.iter().zip(&filters.dec_hi).enumerate() {
            let value = x[(2 * i + 1 + k * (even - 1)) % even];
            a += h * value;
            d += g * value;
        }
        low[i] = a;
        high[i] = d;
    }
    if even < x.len() {
        low[even / 2] = x[even];
    }
}

fn merge_segment(x: &[f64], filters: &WaveletFilters, out: &mut [f64]) {
    let even = x.len() & !1;
    let (low, high) = x.split_at(x.len().div_ceil(2));
    out.fill(0.0);
    // The low passes together have a delay of their length less one
    let delay = filters.rec_lo.len() - 2;
    for i in 0..even / 2 {
        for (k, (h, g)) in filters.rec_lo.iter().zip(&filters.rec_hi).enumerate() {
            out[(2 * i + k + delay * (even - 1)) % even] += h * low[i] + g * high[i];
        }
    }
    if even < x.len() {
        out[even] = low[even / 2];
    }
}

type Step = fn(&[f64], &WaveletFilters, &mut [f64]);

/// Apply a step to the blocks that `level` splits have made, along both axes
fn apply(data: &Array2<f64>, level: usize, filters: &WaveletFilters, step: Step) -> Array2<f64> {
    let rows = |data: &Array2<f64>| {
        let (height, width) = data.dim();
        let parts = segments(width, level);
        let input: Vec<f64> = data.iter().copied().collect();
        let mut output = vec![0.0; input.len()];
        output
            .par_chunks_mut(width)
            .zip(input.par_chunks(width))
            .for_each(|(output, input)| {
                for (start, length) in &parts {
                    let part = *start..start + length;
                    step(&input[part.clone()], filters, &mut output[part]);
                }
            });
        Array2::from_shape_fn((height, width), |(i, j)| output[i * width + j])
    };
    rows(&rows(data).reversed_axes()).reversed_axes()
}

/// All packets of `depth` levels in an array of `planes` planes; the planes behind them are zero
pub(crate) fn decompose(
    image: &Array2<f64>,
    filters: &WaveletFilters,
    depth: usize,
    planes: usize,
) -> Array3<f64> {
    let (height, width) = image.dim();
    let mut coefficients = Array3::zeros((planes, height, width));
    let mut current = image.clone();
    for level in 0..depth {
        current = apply(&current, level, filters, split_segment);
        coefficients.slice_mut(s![level, .., ..]).assign(&current);
    }
    coefficients
}

/// Level and index of the packets of the basis, which must cover the image exactly once
fn basis(
    coefficients: &Array3<f64>,
    tree: &DecompositionTree,
) -> SignalResult<Vec<(usize, usize)>> {
    let error = |text: &str| SignalError::ValueError(text.to_string());
    let mut packets = Vec::with_capacity(tree.optimal_basis.len());
    for position in &tree.optimal_basis {
        let node = tree.nodes.get(*position);
        let node = node.ok_or_else(|| error("The basis names a node that does not exist"))?;
        packet(coefficients, node.level, node.index)
            .ok_or_else(|| error("The basis names a packet that has no coefficients"))?;
        packets.push((node.level, node.index));
    }
    let depth = packets.iter().map(|(level, _)| *level).max().unwrap_or(0);
    let mut parts: Vec<(usize, usize)> = packets
        .iter()
        .map(|(level, index)| {
            let size = 1 << (2 * (depth - level));
            (index * size, size)
        })
        .collect();
    parts.sort_unstable();
    let mut end = 0;
    for (start, size) in parts {
        if start != end {
            return Err(error(
                "The packets of the basis do not cover the image once",
            ));
        }
        end += size;
    }
    if depth == 0 || end != 1 << (2 * depth) {
        return Err(error(
            "The packets of the basis do not cover the image once",
        ));
    }
    Ok(packets)
}

/// The coefficients of the basis, one for each pixel
pub(crate) fn basis_coefficients(
    coefficients: &Array3<f64>,
    tree: &DecompositionTree,
) -> SignalResult<Array2<f64>> {
    let (_, height, width) = coefficients.dim();
    let mut result = Array2::zeros((height, width));
    for (level, index) in basis(coefficients, tree)? {
        let place = block((height, width), level, index);
        if let (Some(((row, rows), (col, cols))), Some(values)) =
            (place, packet(coefficients, level, index))
        {
            let part = s![row..row + rows, col..col + cols];
            result.slice_mut(part).assign(&values);
        }
    }
    Ok(result)
}

/// The image from the packets of the basis; the other packets are not used
pub(crate) fn reconstruct(
    coefficients: &Array3<f64>,
    tree: &DecompositionTree,
    filters: &WaveletFilters,
) -> SignalResult<Array2<f64>> {
    let packets = basis(coefficients, tree)?;
    let (_, height, width) = coefficients.dim();
    let mut current = Array2::zeros((height, width));
    let depth = packets.iter().map(|(level, _)| *level).max().unwrap_or(0);
    for level in (1..=depth).rev() {
        for (_, index) in packets.iter().filter(|(own, _)| *own == level) {
            let place = block((height, width), level, *index);
            if let (Some(((row, rows), (col, cols))), Some(values)) =
                (place, packet(coefficients, level, *index))
            {
                let part = s![row..row + rows, col..col + cols];
                current.slice_mut(part).assign(&values);
            }
        }
        current = apply(&current, level - 1, filters, merge_segment);
    }
    Ok(current)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::dwt::Wavelet;

    /// Energy and image come back for all sizes, also below the length of the filter
    #[test]
    fn test_exact_for_every_size() {
        for (height, width) in [(1, 1), (1, 6), (2, 3), (5, 8), (16, 16), (33, 20)] {
            let image = Array2::from_shape_fn((height, width), |(i, j)| {
                ((i * i + 3 * j) as f64 * 0.7).sin() + 0.2 * j as f64
            });
            for wavelet in [Wavelet::Haar, Wavelet::DB(4), Wavelet::Sym(8)] {
                let filters = wavelet.filters().expect("filters");
                let planes = decompose(&image, &filters, 3, 3);
                let energy: f64 = image.iter().map(|x| x * x).sum();
                let mut current = planes.slice(s![2, .., ..]).to_owned();
                for level in (0..3).rev() {
                    let own: f64 = planes.slice(s![level, .., ..]).iter().map(|x| x * x).sum();
                    assert!(
                        (own - energy).abs() < 1e-10 * energy.max(1.0),
                        "{wavelet:?}"
                    );
                    current = apply(&current, level, &filters, merge_segment);
                }
                let error = (&current - &image)
                    .iter()
                    .fold(0.0_f64, |m, x| m.max(x.abs()));
                assert!(error < 1e-12, "{wavelet:?} {height}x{width}: {error:e}");
            }
        }
    }
}
