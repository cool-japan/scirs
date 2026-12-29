//! Bessel IIR filter design (maximally-flat group delay / linear phase).

use super::design::{self, Band};
use crate::error::SignalResult;
use crate::filter::common::{
    validation::{convert_filter_type, validate_cutoff_frequency, validate_order},
    FilterCoefficients, FilterType, FilterTypeParam,
};
use scirs2_core::numeric::{Float, NumCast};
use std::fmt::Debug;

/// Bessel filter design
///
/// Designs a digital Bessel filter with maximally flat group delay.
/// Bessel filters provide excellent phase linearity, making them ideal
/// for applications requiring minimal phase distortion.
///
/// The cutoff frequency is where the phase is halfway between its limits, as with `norm="phase"`
/// in SciPy: the attenuation there grows with the order.
///
/// For a bandpass or bandstop, `cutoff` is the middle of a narrow band (at most 10 % of it, or 0.05,
/// to each side): use [`bessel_bandpass_bandstop`] to choose the band.
///
/// # Arguments
///
/// * `order` - Filter order
/// * `cutoff` - Cutoff frequency (normalized from 0 to 1)
/// * `filter_type` - Filter type (lowpass, highpass, bandpass, bandstop)
///
/// # Returns
///
/// * A tuple of filter coefficients (b, a)
///
/// # Examples
///
/// ```
/// use scirs2_signal::filter::iir::bessel;
///
/// // Design a 4th order Bessel lowpass filter
/// let (b, a) = bessel(4, 0.3, "lowpass").expect("Operation failed");
/// assert_eq!(b.len(), 5); // Order + 1 coefficients
/// assert_eq!(a.len(), 5);
/// ```
#[allow(dead_code)]
pub fn bessel<T>(
    order: usize,
    cutoff: T,
    filter_type: impl Into<FilterTypeParam>,
) -> SignalResult<FilterCoefficients>
where
    T: Float + NumCast + Debug,
{
    validate_order(order)?;
    let wn = validate_cutoff_frequency(cutoff)?;
    let band = Band::around(wn, convert_filter_type(filter_type.into())?)?;
    design::digital_filter(&design::bessel(order)?, band)
}

/// Bessel bandpass and bandstop filter design
///
/// Designs digital Bessel bandpass or bandstop filters with maximally flat group
/// delay. The total filter order will be 2*order.
///
/// # Arguments
///
/// * `order` - Filter order
/// * `low_freq` - Low cutoff frequency (normalized 0..1)
/// * `high_freq` - High cutoff frequency (normalized 0..1)
/// * `filter_type` - Filter type (must be Bandpass or Bandstop)
///
/// # Examples
///
/// ```
/// use scirs2_signal::filter::iir::bessel_bandpass_bandstop;
/// use scirs2_signal::filter::FilterType;
///
/// let (b, a) = bessel_bandpass_bandstop(2, 0.2, 0.6, FilterType::Bandpass).expect("Operation failed");
/// assert_eq!(b.len(), 5);
/// ```
#[allow(dead_code)]
pub fn bessel_bandpass_bandstop(
    order: usize,
    low_freq: f64,
    high_freq: f64,
    filter_type: FilterType,
) -> SignalResult<FilterCoefficients> {
    validate_order(order)?;
    let band = Band::between(low_freq, high_freq, filter_type)?;
    design::digital_filter(&design::bessel(order)?, band)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Basic sanity check: result must have non-empty coefficient vectors and monic denominator.
    fn check_filter_basic(b: &[f64], a: &[f64], label: &str) {
        assert!(!b.is_empty(), "{}: numerator empty", label);
        assert!(!a.is_empty(), "{}: denominator empty", label);
        // Denominator should be monic (normalised)
        assert!(
            (a[0] - 1.0).abs() < 1e-6,
            "{}: denominator not monic: a[0] = {}",
            label,
            a[0]
        );
        // All coefficients must be finite
        for (i, &v) in b.iter().enumerate() {
            assert!(v.is_finite(), "{}: b[{}] = {} is not finite", label, i, v);
        }
        for (i, &v) in a.iter().enumerate() {
            assert!(v.is_finite(), "{}: a[{}] = {} is not finite", label, i, v);
        }
    }

    #[test]
    fn test_bessel_bandpass() {
        let (b, a) = bessel_bandpass_bandstop(2, 0.2, 0.6, FilterType::Bandpass)
            .expect("bessel bandpass failed");
        check_filter_basic(&b, &a, "bessel bandpass order=2");
        // Denominator degree must be 2*order = 4 (5 coefficients)
        assert_eq!(a.len(), 5, "bessel bandpass denominator length");
    }

    #[test]
    fn test_bessel_bandstop() {
        let (b, a) = bessel_bandpass_bandstop(2, 0.2, 0.6, FilterType::Bandstop)
            .expect("bessel bandstop failed");
        check_filter_basic(&b, &a, "bessel bandstop order=2");
    }

    #[test]
    fn test_bessel_bandpass_order_4() {
        let (b, a) = bessel_bandpass_bandstop(4, 0.1, 0.4, FilterType::Bandpass)
            .expect("bessel bandpass order 4 failed");
        check_filter_basic(&b, &a, "bessel bandpass order=4");
        // Denominator degree must be 2*order = 8 (9 coefficients)
        assert_eq!(a.len(), 9, "bessel bandpass order=4 denominator length");
    }
}
