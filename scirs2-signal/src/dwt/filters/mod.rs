// Wavelet filter definitions and generation functions
//
// This module provides various wavelet filter definitions, including Haar, Daubechies,
// Symlets, Coiflets, Biorthogonal, and Meyer wavelets.
//
// The filter coefficients are split across submodules:
// - biorthogonal: Biorthogonal and reverse biorthogonal wavelets
// - meyer: Meyer and discrete Meyer wavelets

mod biorthogonal;
#[rustfmt::skip]
mod coefficients;
mod meyer;

pub(crate) use coefficients::HALF_SAMPLE_PAIR;

use biorthogonal::{bior_filters, rbior_filters};
use meyer::{dmeyer_filters, meyer_filters};

use crate::error::{SignalError, SignalResult};

#[allow(unused_imports)]
/// Represents a wavelet filter pair (decomposition and reconstruction filters)
#[derive(Clone)]
pub struct WaveletFilters {
    /// Decomposition low-pass filter
    pub dec_lo: Vec<f64>,
    /// Decomposition high-pass filter
    pub dec_hi: Vec<f64>,
    /// Reconstruction low-pass filter
    pub rec_lo: Vec<f64>,
    /// Reconstruction high-pass filter
    pub rec_hi: Vec<f64>,
    /// Wavelet family name
    pub family: String,
    /// Vanishing moments
    pub vanishing_moments: usize,
}

impl WaveletFilters {
    /// Create a new set of wavelet filters
    pub fn new(
        dec_lo: Vec<f64>,
        dec_hi: Vec<f64>,
        rec_lo: Vec<f64>,
        rec_hi: Vec<f64>,
        family: &str,
        vanishing_moments: usize,
    ) -> Self {
        WaveletFilters {
            dec_lo,
            dec_hi,
            rec_lo,
            rec_hi,
            family: family.to_string(),
            vanishing_moments,
        }
    }
}

/// Predefined wavelet types
#[derive(Debug, Copy, Clone, PartialEq, Eq, Hash, serde::Serialize, serde::Deserialize)]
pub enum Wavelet {
    /// Haar wavelet (equivalent to db1)
    Haar,
    /// Daubechies wavelets with N vanishing moments
    DB(usize),
    /// Coiflet wavelets with N vanishing moments
    Coif(usize),
    /// Coiflet wavelets with N vanishing moments (alternative name)
    Coiflet(usize),
    /// Symlet wavelets with N vanishing moments
    Sym(usize),
    /// Biorthogonal wavelets with Nr/Nd vanishing moments
    BiorNrNd { nr: usize, nd: usize },
    /// Reverse biorthogonal wavelets with Nr/Nd vanishing moments
    RBioNrNd { nr: usize, nd: usize },
    /// Meyer wavelet
    Meyer,
    /// Discrete Meyer wavelet
    DMeyer,
    /// Compatibility alias for Daubechies 4
    Daubechies4,
}

impl Wavelet {
    /// Get the filters for this wavelet
    pub fn filters(&self) -> SignalResult<WaveletFilters> {
        match *self {
            Wavelet::Haar => Ok(haar_filters()),
            Wavelet::DB(n) => {
                if n == 0 {
                    return Err(SignalError::ValueError(
                        "Daubechies wavelet order must be at least 1".to_string(),
                    ));
                }
                if n > 20 {
                    return Err(SignalError::ValueError(
                        "Daubechies wavelet order must be at most 20".to_string(),
                    ));
                }
                db_filters(n)
            }
            Wavelet::Sym(n) => {
                if n < 2 {
                    return Err(SignalError::ValueError(
                        "Symlet wavelet order must be at least 2".to_string(),
                    ));
                }
                if n > 20 {
                    return Err(SignalError::ValueError(
                        "Symlet wavelet order must be at most 20".to_string(),
                    ));
                }
                sym_filters(n)
            }
            Wavelet::Coif(n) => {
                if n == 0 {
                    return Err(SignalError::ValueError(
                        "Coiflet wavelet order must be at least 1".to_string(),
                    ));
                }
                if n > 5 {
                    return Err(SignalError::ValueError(
                        "Coiflet wavelet order must be at most 5".to_string(),
                    ));
                }
                coif_filters(n)
            }
            Wavelet::Coiflet(n) => {
                if n == 0 {
                    return Err(SignalError::ValueError(
                        "Coiflet wavelet order must be at least 1".to_string(),
                    ));
                }
                if n > 5 {
                    return Err(SignalError::ValueError(
                        "Coiflet wavelet order must be at most 5".to_string(),
                    ));
                }
                coif_filters(n)
            }
            Wavelet::BiorNrNd { nr, nd } => bior_filters(nr, nd),
            Wavelet::RBioNrNd { nr, nd } => rbior_filters(nr, nd),
            Wavelet::Meyer => meyer_filters(),
            Wavelet::DMeyer => dmeyer_filters(),
            Wavelet::Daubechies4 => db_filters(4),
        }
    }

    /// Get the filter length for this wavelet
    pub fn get_filter_length(&self) -> SignalResult<usize> {
        match self.filters() {
            Ok(filters) => Ok(filters.dec_lo.len()),
            Err(e) => Err(e),
        }
    }
}

/// Haar wavelet filters
#[allow(dead_code)]
fn haar_filters() -> WaveletFilters {
    let dec_lo = vec![0.7071067811865475, 0.7071067811865475];
    let dec_hi = vec![-0.7071067811865475, 0.7071067811865475];
    let rec_lo = vec![0.7071067811865475, 0.7071067811865475];
    let rec_hi = vec![0.7071067811865475, -0.7071067811865475];

    WaveletFilters::new(dec_lo, dec_hi, rec_lo, rec_hi, "db1", 1)
}

/// Filters of an orthogonal wavelet from its low pass
///
/// The high pass is the alternating flip of the low pass, and the filters of the reconstruction are
/// those of the decomposition in reverse order.
pub(crate) fn orthogonal(dec_lo: &[f64], name: &str, order: usize) -> WaveletFilters {
    let sign = |i: usize| if i.is_multiple_of(2) { 1.0 } else { -1.0 };
    let flipped = dec_lo.iter().rev().enumerate();
    let dec_hi: Vec<f64> = flipped.map(|(i, h)| sign(i) * h).collect();
    let rec_lo = dec_lo.iter().rev().copied().collect();
    let rec_hi = dec_hi.iter().rev().copied().collect();
    WaveletFilters::new(dec_lo.to_vec(), dec_hi, rec_lo, rec_hi, name, order)
}

/// Filter number `order - first` of a table
fn from_table(
    table: &[&[f64]],
    first: usize,
    order: usize,
    name: &str,
) -> SignalResult<WaveletFilters> {
    let filter = order.checked_sub(first).and_then(|i| table.get(i));
    let filter = filter.ok_or_else(|| {
        let last = first + table.len() - 1;
        SignalError::ValueError(format!(
            "Wavelet {name}{order} is not supported. Valid orders: {first} to {last}."
        ))
    })?;
    Ok(orthogonal(filter, &format!("{name}{order}"), order))
}

/// Daubechies wavelet filters
fn db_filters(n: usize) -> SignalResult<WaveletFilters> {
    if n == 1 {
        return Ok(haar_filters()); // db1 is the same as haar
    }
    from_table(&coefficients::DAUBECHIES, 1, n, "db")
}

/// Symlet wavelet filters
fn sym_filters(n: usize) -> SignalResult<WaveletFilters> {
    from_table(&coefficients::SYMLETS, 2, n, "sym")
}

/// Coiflet wavelet filters
fn coif_filters(n: usize) -> SignalResult<WaveletFilters> {
    from_table(&coefficients::COIFLETS, 1, n, "coif")
}
