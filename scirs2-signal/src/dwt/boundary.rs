// Signal boundary extension methods
//
// This module provides methods for extending signals at boundaries to handle edge effects
// when applying wavelet transforms. Different extension modes are supported, including
// symmetric, periodic, reflect, constant, and zero padding.

use crate::error::{SignalError, SignalResult};

#[allow(unused_imports)]
/// Extend a signal to handle boundary conditions for wavelet transforms
///
/// # Arguments
///
/// * `signal` - Input signal
/// * `filter_len` - Length of the wavelet filter
/// * `mode` - Extension mode: "symmetric", "periodic", "reflect", "constant", or "zero"
///
/// # Returns
///
/// The extended signal
///
/// # Examples
///
/// ```
/// use scirs2_signal::dwt::extend_signal;
///
/// let signal = vec![1.0, 2.0, 3.0, 4.0];
/// let extended = extend_signal(&signal, 4, "symmetric").expect("operation should succeed");
/// // Result will have padding before and after original signal
/// ```
pub fn extend_signal(signal: &[f64], filterlen: usize, mode: &str) -> SignalResult<Vec<f64>> {
    let n = signal.len();
    let pad = filterlen.saturating_sub(1);

    if n == 0 {
        return Ok(vec![0.0; 2 * pad]);
    }

    // Sample at position i, counted from the first sample of the signal
    let (period, last) = (2 * n as i64, n as i64 - 1);
    let sample: Box<dyn Fn(i64) -> f64 + '_> = match mode {
        // d c b a | a b c d | d c b a
        "symmetric" => Box::new(move |i| {
            let i = i.rem_euclid(period);
            signal[i.min(period - 1 - i) as usize]
        }),
        // d c b | a b c d | c b a
        "reflect" => Box::new(move |i| {
            if last == 0 {
                return signal[0];
            }
            let i = i.rem_euclid(2 * last);
            signal[i.min(2 * last - i) as usize]
        }),
        "periodic" => Box::new(move |i| signal[i.rem_euclid(n as i64) as usize]),
        "constant" => Box::new(move |i| signal[i.clamp(0, last) as usize]),
        "zero" => Box::new(move |i| {
            if (0..=last).contains(&i) {
                signal[i as usize]
            } else {
                0.0
            }
        }),
        _ => {
            return Err(SignalError::ValueError(format!(
                "Unsupported extension mode: {}. Valid modes are 'symmetric', 'periodic', 'reflect', 'constant', and 'zero'.",
                mode
            )));
        }
    };

    let pad = pad as i64;
    Ok((-pad..n as i64 + pad).map(sample).collect())
}
