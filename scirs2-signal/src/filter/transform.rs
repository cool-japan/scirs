// Filter transformation functions
//
// This module provides comprehensive transformation functions for converting between
// different filter representations including analog-to-digital transforms, frequency
// transformations, and conversions between zeros-poles-gain and transfer function forms.

use super::common::{
    math::prewarp_frequency, validation::validate_band_frequencies, FilterCoefficients,
    ZerosPolesGain,
};
use super::iir::design;
use crate::error::{SignalError, SignalResult};
use crate::lti::design::tf;
use crate::lti::TransferFunction;
use scirs2_core::numeric::Complex64;
use scirs2_core::numeric::Zero;

/// Zeros, poles and gain of a filter that does not have more zeros than poles
fn proper(zeros: &[Complex64], poles: &[Complex64], gain: f64) -> SignalResult<ZerosPolesGain> {
    if zeros.len() > poles.len() {
        return Err(SignalError::ValueError(
            "A filter must not have more zeros than poles".to_string(),
        ));
    }
    Ok((zeros.to_vec(), poles.to_vec(), gain))
}

#[allow(unused_imports)]
/// Apply bilinear transform to convert analog filter to digital
///
/// The bilinear transform is a method for converting analog filter designs to digital
/// filter designs. It maps the s-plane to the z-plane using the transformation:
/// s = 2 * sample_rate * (z - 1) / (z + 1). A filter with fewer zeros than poles gets the missing
/// zeros at z = -1.
///
/// # Arguments
///
/// * `zeros` - Analog zeros in the s-domain
/// * `poles` - Analog poles in the s-domain
/// * `gain` - Analog gain
/// * `sample_rate` - Sampling rate (Hz)
///
/// # Returns
///
/// * Tuple of (digital_zeros, digital_poles, digital_gain)
///
/// # Examples
///
/// ```
/// use scirs2_signal::filter::transform::bilinear_transform;
/// use scirs2_core::numeric::Complex64;
///
/// // Convert simple analog integrator to digital
/// let analog_poles = vec![Complex64::new(0.0, 0.0)];
/// let analog_zeros = vec![];
/// let (z, p, k) = bilinear_transform(&analog_zeros, &analog_poles, 1.0, 1000.0).expect("operation should succeed");
/// ```
#[allow(dead_code)]
pub fn bilinear_transform(
    zeros: &[Complex64],
    poles: &[Complex64],
    gain: f64,
    sample_rate: f64,
) -> SignalResult<(Vec<Complex64>, Vec<Complex64>, f64)> {
    if sample_rate.is_nan() || sample_rate <= 0.0 {
        return Err(SignalError::ValueError(
            "Sample rate must be positive".to_string(),
        ));
    }
    let analog = proper(zeros, poles, gain)?;
    Ok(design::to_digital(&analog, 2.0 * sample_rate))
}

/// Convert zeros, poles, and gain to transfer function coefficients
///
/// Converts a filter representation in zeros-poles-gain form to
/// transfer function coefficients (numerator and denominator polynomials).
/// This is a more comprehensive version than the internal zpk_to_tf function.
///
/// # Arguments
///
/// * `zeros` - Filter zeros
/// * `poles` - Filter poles
/// * `gain` - Filter gain
///
/// # Returns
///
/// * Tuple of (numerator_coeffs, denominator_coeffs)
///
/// # Examples
///
/// ```
/// use scirs2_signal::filter::transform::zpk_to_tf;
/// use scirs2_core::numeric::Complex64;
///
/// // Convert simple first-order system
/// let zeros = vec![];
/// let poles = vec![Complex64::new(-1.0, 0.0)];
/// let (b, a) = zpk_to_tf(&zeros, &poles, 1.0).expect("operation should succeed");
/// ```
#[allow(dead_code)]
pub fn zpk_to_tf(
    zeros: &[Complex64],
    poles: &[Complex64],
    gain: f64,
) -> SignalResult<FilterCoefficients> {
    // Build numerator polynomial from zeros
    let mut num_poly = vec![Complex64::new(1.0, 0.0)];
    for &zero in zeros {
        // Multiply polynomial by (z - zero)
        let mut new_poly = vec![Complex64::new(0.0, 0.0); num_poly.len() + 1];

        // Multiply by z (shift coefficients)
        for (i, &coeff) in num_poly.iter().enumerate() {
            new_poly[i] += coeff;
        }

        // Subtract zero times polynomial
        for (i, &coeff) in num_poly.iter().enumerate() {
            new_poly[i + 1] -= zero * coeff;
        }

        num_poly = new_poly;
    }

    // Build denominator polynomial from poles
    let mut den_poly = vec![Complex64::new(1.0, 0.0)];
    for &pole in poles {
        // Multiply polynomial by (z - pole)
        let mut new_poly = vec![Complex64::new(0.0, 0.0); den_poly.len() + 1];

        // Multiply by z (shift coefficients)
        for (i, &coeff) in den_poly.iter().enumerate() {
            new_poly[i] += coeff;
        }

        // Subtract pole times polynomial
        for (i, &coeff) in den_poly.iter().enumerate() {
            new_poly[i + 1] -= pole * coeff;
        }

        den_poly = new_poly;
    }

    // Apply gain to numerator
    for coeff in &mut num_poly {
        *coeff *= gain;
    }

    // Convert complex coefficients to real (should be real for proper filter design)
    let b: Vec<f64> = num_poly
        .iter()
        .map(|c| {
            if c.im.abs() > 1e-10 {
                eprintln!(
                    "Warning: Numerator coefficient has significant imaginary part: {}",
                    c.im
                );
            }
            c.re
        })
        .collect();

    let a: Vec<f64> = den_poly
        .iter()
        .map(|c| {
            if c.im.abs() > 1e-10 {
                eprintln!(
                    "Warning: Denominator coefficient has significant imaginary part: {}",
                    c.im
                );
            }
            c.re
        })
        .collect();

    // Ensure denominator is monic (leading coefficient = 1)
    if a.is_empty() || a[0].abs() < 1e-15 {
        return Err(SignalError::ValueError(
            "Invalid denominator polynomial".to_string(),
        ));
    }

    let a0 = a[0];
    let b_normalized: Vec<f64> = b.iter().map(|&coeff| coeff / a0).collect();
    let a_normalized: Vec<f64> = a.iter().map(|&coeff| coeff / a0).collect();

    Ok((b_normalized, a_normalized))
}

/// Convert transfer function coefficients to zeros, poles, and gain
///
/// Converts transfer function coefficients (numerator and denominator polynomials)
/// to zeros-poles-gain representation. This is the inverse of zpk_to_tf.
///
/// # Arguments
///
/// * `b` - Numerator coefficients
/// * `a` - Denominator coefficients
///
/// # Returns
///
/// * Tuple of (zeros, poles, gain)
///
/// # Examples
///
/// ```
/// use scirs2_signal::filter::transform::tf_to_zpk;
///
/// // Convert simple first-order transfer function
/// let b = vec![1.0];
/// let a = vec![1.0, 1.0]; // H(z) = 1 / (z + 1)
/// let (zeros, poles, gain) = tf_to_zpk(&b, &a).expect("operation should succeed");
/// ```
#[allow(dead_code)]
pub fn tf_to_zpk(b: &[f64], a: &[f64]) -> SignalResult<(Vec<Complex64>, Vec<Complex64>, f64)> {
    if a.is_empty() || a[0].abs() < 1e-15 {
        return Err(SignalError::ValueError(
            "Invalid denominator coefficients".to_string(),
        ));
    }

    // Find zeros (roots of numerator)
    let zeros = crate::poly::roots(b)?;

    // Find poles (roots of denominator)
    let poles = crate::poly::roots(a)?;

    // The gain is the quotient of the leading coefficients.
    let gain = b.iter().find(|c| **c != 0.0).map_or(0.0, |c| c / a[0]);

    Ok((zeros, poles, gain))
}

/// Apply lowpass to lowpass frequency transformation
///
/// Transforms a lowpass prototype filter to another lowpass filter with
/// different cutoff frequency.
///
/// The band is given by digital frequencies; the result is an analog filter whose
/// [`bilinear_transform`] with the sampling rate 1 has this band.
///
/// # Arguments
///
/// * `zeros` - Prototype zeros
/// * `poles` - Prototype poles
/// * `gain` - Prototype gain
/// * `new_cutoff` - New cutoff frequency (normalized, 0 to 1)
///
/// # Returns
///
/// * Transformed (zeros, poles, gain)
#[allow(dead_code)]
pub fn lp_to_lp_transform(
    zeros: &[Complex64],
    poles: &[Complex64],
    gain: f64,
    new_cutoff: f64,
) -> SignalResult<(Vec<Complex64>, Vec<Complex64>, f64)> {
    if !(new_cutoff > 0.0 && new_cutoff < 1.0) {
        return Err(SignalError::ValueError(
            "Cutoff frequency must be between 0 and 1".to_string(),
        ));
    }
    let prototype = proper(zeros, poles, gain)?;
    Ok(design::to_lowpass(
        &prototype,
        prewarp_frequency(new_cutoff),
    ))
}

/// Apply lowpass to highpass frequency transformation
///
/// Transforms a lowpass prototype filter to a highpass filter using
/// the transformation s -> cutoff_freq / s.
///
/// The band is given by digital frequencies; the result is an analog filter whose
/// [`bilinear_transform`] with the sampling rate 1 has this band.
///
/// # Arguments
///
/// * `zeros` - Prototype zeros
/// * `poles` - Prototype poles  
/// * `gain` - Prototype gain
/// * `cutoff` - Cutoff frequency (normalized, 0 to 1)
///
/// # Returns
///
/// * Transformed (zeros, poles, gain)
#[allow(dead_code)]
pub fn lp_to_hp_transform(
    zeros: &[Complex64],
    poles: &[Complex64],
    gain: f64,
    cutoff: f64,
) -> SignalResult<(Vec<Complex64>, Vec<Complex64>, f64)> {
    if !(cutoff > 0.0 && cutoff < 1.0) {
        return Err(SignalError::ValueError(
            "Cutoff frequency must be between 0 and 1".to_string(),
        ));
    }
    let prototype = proper(zeros, poles, gain)?;
    Ok(design::to_highpass(&prototype, prewarp_frequency(cutoff)))
}

/// Apply lowpass to bandpass frequency transformation
///
/// Transforms a lowpass prototype filter to a bandpass filter using
/// the transformation s -> (s^2 + wc^2) / (s * BW) where wc is center frequency
/// and BW is bandwidth.
///
/// The band is given by digital frequencies; the result is an analog filter whose
/// [`bilinear_transform`] with the sampling rate 1 has this band.
///
/// # Arguments
///
/// * `zeros` - Prototype zeros
/// * `poles` - Prototype poles
/// * `gain` - Prototype gain
/// * `low_freq` - Low cutoff frequency (normalized, 0 to 1)
/// * `high_freq` - High cutoff frequency (normalized, 0 to 1)
///
/// # Returns
///
/// * Transformed (zeros, poles, gain)
#[allow(dead_code)]
pub fn lp_to_bp_transform(
    zeros: &[Complex64],
    poles: &[Complex64],
    gain: f64,
    low_freq: f64,
    high_freq: f64,
) -> SignalResult<(Vec<Complex64>, Vec<Complex64>, f64)> {
    validate_band_frequencies(low_freq, high_freq)?;
    let prototype = proper(zeros, poles, gain)?;
    Ok(design::to_bandpass(
        &prototype,
        prewarp_frequency(low_freq),
        prewarp_frequency(high_freq),
    ))
}

/// Apply lowpass to bandstop frequency transformation
///
/// Transforms a lowpass prototype filter to a bandstop filter using
/// the transformation s -> (s * BW) / (s^2 + wc^2).
///
/// The band is given by digital frequencies; the result is an analog filter whose
/// [`bilinear_transform`] with the sampling rate 1 has this band.
///
/// # Arguments
///
/// * `zeros` - Prototype zeros
/// * `poles` - Prototype poles
/// * `gain` - Prototype gain
/// * `low_freq` - Low cutoff frequency (normalized, 0 to 1)
/// * `high_freq` - High cutoff frequency (normalized, 0 to 1)
///
/// # Returns
///
/// * Transformed (zeros, poles, gain)
#[allow(dead_code)]
pub fn lp_to_bs_transform(
    zeros: &[Complex64],
    poles: &[Complex64],
    gain: f64,
    low_freq: f64,
    high_freq: f64,
) -> SignalResult<(Vec<Complex64>, Vec<Complex64>, f64)> {
    validate_band_frequencies(low_freq, high_freq)?;
    let prototype = proper(zeros, poles, gain)?;
    Ok(design::to_bandstop(
        &prototype,
        prewarp_frequency(low_freq),
        prewarp_frequency(high_freq),
    ))
}

/// Normalize filter coefficients
///
/// Normalizes filter coefficients to ensure the denominator has a leading
/// coefficient of 1.0, which is the standard form for digital filters.
///
/// # Arguments
///
/// * `b` - Numerator coefficients
/// * `a` - Denominator coefficients
///
/// # Returns
///
/// * Normalized (numerator, denominator) coefficients
#[allow(dead_code)]
pub fn normalize_coefficients(b: &[f64], a: &[f64]) -> SignalResult<FilterCoefficients> {
    if a.is_empty() || a[0].abs() < 1e-15 {
        return Err(SignalError::ValueError(
            "Invalid denominator coefficients".to_string(),
        ));
    }

    let a0 = a[0];
    let b_norm: Vec<f64> = b.iter().map(|&coeff| coeff / a0).collect();
    let a_norm: Vec<f64> = a.iter().map(|&coeff| coeff / a0).collect();

    Ok((b_norm, a_norm))
}

// Helper function for polynomial root finding
