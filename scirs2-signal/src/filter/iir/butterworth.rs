//! Butterworth IIR filter design (maximally-flat-magnitude passband).

use super::design::{self, Band};
use crate::error::SignalResult;
use crate::filter::common::{
    validation::{convert_filter_type, validate_cutoff_frequency, validate_order},
    FilterCoefficients, FilterType, FilterTypeParam,
};
use scirs2_core::numeric::{Float, NumCast};
use std::fmt::Debug;

/// Butterworth filter design
///
/// Designs a digital Butterworth filter with maximally flat frequency response
/// in the passband. Butterworth filters provide the best approximation to the
/// ideal "brick wall" filter response in the passband.
///
/// For a bandpass or bandstop, `cutoff` is the middle of a narrow band (at most 10 % of it, or 0.05,
/// to each side): use [`butter_bandpass_bandstop`] to choose the band.
///
/// # Arguments
///
/// * `order` - Filter order (higher order = steeper roll-off)
/// * `cutoff` - Cutoff frequency (normalized from 0 to 1, where 1 is Nyquist frequency)
/// * `filter_type` - Filter type (lowpass, highpass, bandpass, bandstop)
///
/// # Returns
///
/// * A tuple of filter coefficients (b, a) where b are the numerator coefficients
///   and a are the denominator coefficients
///
/// # Examples
///
/// ```
/// use scirs2_signal::filter::iir::butter;
/// use scirs2_signal::filter::FilterType;
///
/// // Design a 4th order lowpass Butterworth filter with cutoff at 0.2 times Nyquist
/// let (b, a) = butter(4, 0.2, FilterType::Lowpass).expect("Operation failed");
///
/// // Using string parameter
/// let (b, a) = butter(4, 0.2, "lowpass").expect("Operation failed");
/// ```
#[allow(dead_code)]
pub fn butter<T>(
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
    design::digital_filter(&design::butterworth(order), band)
}

/// Butterworth bandpass/bandstop filter design
///
/// Design Butterworth bandpass or bandstop filters with explicit low and high cutoff frequencies.
/// This function provides proper design for multi-band filters.
///
/// # Arguments
///
/// * `order` - Filter order (total poles will be 2*order for bandpass/bandstop)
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
/// use scirs2_signal::filter::iir::butter_bandpass_bandstop;
/// use scirs2_signal::filter::FilterType;
///
/// // Design a 4th order bandpass Butterworth filter from 0.1 to 0.4 times Nyquist
/// let (b, a) = butter_bandpass_bandstop(4, 0.1, 0.4, FilterType::Bandpass).expect("Operation failed");
/// ```
#[allow(dead_code)]
pub fn butter_bandpass_bandstop(
    order: usize,
    low_freq: f64,
    high_freq: f64,
    filter_type: FilterType,
) -> SignalResult<FilterCoefficients> {
    validate_order(order)?;
    let band = Band::between(low_freq, high_freq, filter_type)?;
    design::digital_filter(&design::butterworth(order), band)
}
