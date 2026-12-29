// Biorthogonal and Reverse Biorthogonal wavelet filter coefficients
//
// Biorthogonal wavelets use different filters for decomposition and reconstruction,
// allowing symmetric/linear-phase filters.

use super::coefficients::BIORTHOGONAL;
use super::WaveletFilters;
use crate::error::{SignalError, SignalResult};

/// Helper to create high-pass filters from low-pass using QMF relationship
/// Zeros before and after the filter
fn padded(filter: &[f64], before: usize, length: usize) -> Vec<f64> {
    let mut result = vec![0.0; length];
    result[before..before + filter.len()].copy_from_slice(filter);
    result
}

#[allow(dead_code)]
pub(super) fn bior_filters(nr: usize, nd: usize) -> SignalResult<WaveletFilters> {
    let valid_combinations = [
        (1, 1),
        (1, 3),
        (1, 5),
        (2, 2),
        (2, 4),
        (2, 6),
        (2, 8),
        (3, 1),
        (3, 3),
        (3, 5),
        (3, 7),
        (3, 9),
        (4, 4),
        (5, 5),
        (6, 8),
    ];

    if !valid_combinations.contains(&(nr, nd)) {
        return Err(SignalError::ValueError(format!(
            "Invalid biorthogonal wavelet specification: bior{}.{}. Valid combinations are: {:?}",
            nr, nd, valid_combinations
        )));
    }

    let entry = BIORTHOGONAL.iter().find(|e| (e.0, e.1) == (nr, nd));
    let Some((_, _, dec_lo, rec_lo)) = entry else {
        return Err(SignalError::ValueError(format!(
            "bior{nr}.{nd} is not supported"
        )));
    };

    // All four filters get the same even length. The centre of the product of the low passes must be
    // at the odd position `length - 1`; the zeros in front of the filters provide for it.
    let length = dec_lo.len().max(rec_lo.len()).next_multiple_of(2);
    let front = (length - dec_lo.len()).div_ceil(2);
    let dec_lo_padded = padded(dec_lo, front, length);
    let front = length - (dec_lo.len() + rec_lo.len()) / 2 - front;
    let rec_lo_padded = padded(rec_lo, front, length);

    let sign = |i: usize| if i.is_multiple_of(2) { 1.0 } else { -1.0 };
    let alternating = |filter: &[f64], first: f64| -> Vec<f64> {
        let values = filter.iter().enumerate();
        values.map(|(i, x)| first * sign(i) * x).collect()
    };
    let dec_hi = alternating(&rec_lo_padded, 1.0);
    let rec_hi = alternating(&dec_lo_padded, -1.0);
    let name = format!("bior{nr}.{nd}");
    Ok(WaveletFilters::new(
        dec_lo_padded,
        dec_hi,
        rec_lo_padded,
        rec_hi,
        &name,
        nr,
    ))
}

#[allow(dead_code)]
pub(super) fn rbior_filters(nr: usize, nd: usize) -> SignalResult<WaveletFilters> {
    let valid_combinations = [
        (1, 1),
        (1, 3),
        (1, 5),
        (2, 2),
        (2, 4),
        (2, 6),
        (2, 8),
        (3, 1),
        (3, 3),
        (3, 5),
        (3, 7),
        (3, 9),
        (4, 4),
        (5, 5),
        (6, 8),
    ];

    if !valid_combinations.contains(&(nr, nd)) {
        return Err(SignalError::ValueError(format!(
            "Invalid reverse biorthogonal wavelet specification: rbio{}.{}. Valid combinations are: {:?}",
            nr, nd, valid_combinations
        )));
    }

    // The filters of the decomposition and of the reconstruction change places, in reverse order
    let bior = bior_filters(nr, nd)?;
    let reversed = |filter: Vec<f64>| filter.into_iter().rev().collect();
    Ok(WaveletFilters::new(
        reversed(bior.rec_lo),
        reversed(bior.rec_hi),
        reversed(bior.dec_lo),
        reversed(bior.dec_hi),
        &format!("rbio{}.{}", nr, nd),
        nr,
    ))
}
