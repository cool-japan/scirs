//! Chebyshev Type I (equiripple passband) and Type II (equiripple stopband)
//! IIR filter design.

use super::design::{self, Band};
use crate::error::{SignalError, SignalResult};
use crate::filter::common::{
    validation::{convert_filter_type, validate_cutoff_frequency, validate_order},
    FilterCoefficients, FilterType, FilterTypeParam,
};
use scirs2_core::numeric::{Float, NumCast};
use std::fmt::Debug;

/// Chebyshev Type I filter design
///
/// Designs a digital Chebyshev Type I filter with equiripple passband and
/// monotonic stopband. Provides steeper roll-off than Butterworth at the
/// cost of passband ripple.
///
/// For a bandpass or bandstop, `cutoff` is the middle of a narrow band (at most 10 % of it, or 0.05,
/// to each side): use [`cheby1_bandpass_bandstop`] to choose the band.
///
/// # Arguments
///
/// * `order` - Filter order
/// * `ripple` - Passband ripple in dB (e.g., 0.5 for 0.5 dB ripple)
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
/// use scirs2_signal::filter::iir::cheby1;
///
/// // Design a 4th order Chebyshev I lowpass filter with 0.5 dB ripple
/// let (b, a) = cheby1(4, 0.5, 0.3, "lowpass").expect("Operation failed");
/// ```
#[allow(dead_code)]
pub fn cheby1<T>(
    order: usize,
    ripple: f64,
    cutoff: T,
    filter_type: impl Into<FilterTypeParam>,
) -> SignalResult<FilterCoefficients>
where
    T: Float + NumCast + Debug,
{
    validate_order(order)?;
    let wn = validate_cutoff_frequency(cutoff)?;
    let filter_type = convert_filter_type(filter_type.into())?;
    if ripple.is_nan() || ripple <= 0.0 {
        return Err(SignalError::ValueError(
            "Ripple must be positive".to_string(),
        ));
    }
    let band = Band::around(wn, filter_type)?;
    design::digital_filter(&design::chebyshev1(order, ripple), band)
}

/// Chebyshev Type I bandpass and bandstop filter design
///
/// Designs digital Chebyshev Type I bandpass or bandstop filters with specified
/// passband ripple and frequency band. The total filter order will be 2*order.
///
/// # Arguments
///
/// * `order` - Filter order (total poles will be 2*order for bandpass/bandstop)
/// * `ripple` - Passband ripple in dB (e.g., 0.5 for 0.5 dB ripple)
/// * `low_freq` - Low cutoff frequency (normalized from 0 to 1)
/// * `high_freq` - High cutoff frequency (normalized from 0 to 1)
/// * `filter_type` - Filter type (must be Bandpass or Bandstop)
///
/// # Returns
///
/// * A tuple of filter coefficients (b, a)
///
/// # Examples
///
/// ```
/// use scirs2_signal::filter::iir::cheby1_bandpass_bandstop;
/// use scirs2_signal::filter::FilterType;
///
/// // Design a 2nd order Chebyshev I bandpass filter (4 poles total)
/// let (b, a) = cheby1_bandpass_bandstop(2, 0.5, 0.2, 0.6, FilterType::Bandpass).expect("Operation failed");
/// ```
#[allow(dead_code)]
pub fn cheby1_bandpass_bandstop<T, U>(
    order: usize,
    ripple: f64,
    low_freq: T,
    high_freq: U,
    filter_type: FilterType,
) -> SignalResult<FilterCoefficients>
where
    T: Float + NumCast + Debug,
    U: Float + NumCast + Debug,
{
    validate_order(order)?;
    let low = validate_cutoff_frequency(low_freq)?;
    let high = validate_cutoff_frequency(high_freq)?;
    if ripple.is_nan() || ripple <= 0.0 {
        return Err(SignalError::ValueError(
            "Ripple must be positive".to_string(),
        ));
    }
    let band = Band::between(low, high, filter_type)?;
    design::digital_filter(&design::chebyshev1(order, ripple), band)
}

/// Chebyshev Type II filter design  
///
/// Designs a digital Chebyshev Type II filter with monotonic passband and
/// equiripple stopband. Provides better stopband attenuation than Type I.
///
/// For a bandpass or bandstop, `cutoff` is the middle of a narrow band (at most 10 % of it, or 0.05,
/// to each side): use [`cheby2_bandpass_bandstop`] to choose the band.
///
/// # Arguments
///
/// * `order` - Filter order
/// * `attenuation` - Stopband attenuation in dB (e.g., 40.0 for 40 dB attenuation)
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
/// use scirs2_signal::filter::iir::cheby2;
///
/// // Design a 4th order Chebyshev II lowpass filter with 40 dB stopband attenuation
/// let (b, a) = cheby2(4, 40.0, 0.3, "lowpass").expect("Operation failed");
/// assert_eq!(b.len(), 5); // Order + 1 coefficients
/// assert_eq!(a.len(), 5);
/// ```
#[allow(dead_code)]
pub fn cheby2<T>(
    order: usize,
    attenuation: f64,
    cutoff: T,
    filter_type: impl Into<FilterTypeParam>,
) -> SignalResult<FilterCoefficients>
where
    T: Float + NumCast + Debug,
{
    validate_order(order)?;
    let wn = validate_cutoff_frequency(cutoff)?;
    let filter_type = convert_filter_type(filter_type.into())?;
    if attenuation.is_nan() || attenuation <= 0.0 {
        return Err(SignalError::ValueError(
            "Attenuation must be positive".to_string(),
        ));
    }
    let band = Band::around(wn, filter_type)?;
    design::digital_filter(&design::chebyshev2(order, attenuation), band)
}

/// Chebyshev Type II bandpass and bandstop filter design
///
/// Designs digital Chebyshev Type II bandpass or bandstop filters with specified
/// stopband attenuation and frequency band. The total filter order will be 2*order.
///
/// # Arguments
///
/// * `order` - Filter order (total poles will be 2*order for bandpass/bandstop)
/// * `attenuation` - Stopband attenuation in dB (e.g., 40.0 for 40 dB)
/// * `low_freq` - Low cutoff frequency (normalized 0..1)
/// * `high_freq` - High cutoff frequency (normalized 0..1)
/// * `filter_type` - Filter type (must be Bandpass or Bandstop)
///
/// # Examples
///
/// ```
/// use scirs2_signal::filter::iir::cheby2_bandpass_bandstop;
/// use scirs2_signal::filter::FilterType;
///
/// let (b, a) = cheby2_bandpass_bandstop(2, 40.0, 0.2, 0.6, FilterType::Bandpass).expect("Operation failed");
/// assert_eq!(b.len(), 5); // 2*order + 1
/// ```
#[allow(dead_code)]
pub fn cheby2_bandpass_bandstop<T, U>(
    order: usize,
    attenuation: f64,
    low_freq: T,
    high_freq: U,
    filter_type: FilterType,
) -> SignalResult<FilterCoefficients>
where
    T: Float + NumCast + Debug,
    U: Float + NumCast + Debug,
{
    validate_order(order)?;
    let low = validate_cutoff_frequency(low_freq)?;
    let high = validate_cutoff_frequency(high_freq)?;
    if attenuation.is_nan() || attenuation <= 0.0 {
        return Err(SignalError::ValueError(
            "Attenuation must be positive".to_string(),
        ));
    }
    let band = Band::between(low, high, filter_type)?;
    design::digital_filter(&design::chebyshev2(order, attenuation), band)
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
    fn test_cheby2_bandpass() {
        let (b, a) = cheby2_bandpass_bandstop(2, 40.0, 0.2_f64, 0.6_f64, FilterType::Bandpass)
            .expect("cheby2 bandpass failed");
        check_filter_basic(&b, &a, "cheby2 bandpass order=2");
        // Denominator degree must be 2*order = 4 (5 coefficients)
        assert_eq!(a.len(), 5, "cheby2 bandpass denominator length");
    }

    #[test]
    fn test_cheby2_bandstop() {
        let (b, a) = cheby2_bandpass_bandstop(2, 40.0, 0.2_f64, 0.6_f64, FilterType::Bandstop)
            .expect("cheby2 bandstop failed");
        check_filter_basic(&b, &a, "cheby2 bandstop order=2");
    }

    #[test]
    fn test_cheby2_bandpass_invalid_freq() {
        // low >= high should fail
        let result = cheby2_bandpass_bandstop(2, 40.0, 0.6_f64, 0.2_f64, FilterType::Bandpass);
        assert!(result.is_err());
    }
}
