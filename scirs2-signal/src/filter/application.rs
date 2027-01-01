// Filter application and signal processing functions
//
// This module provides functions for applying filters to signals including
// forward-backward filtering (filtfilt), direct filtering (lfilter), minimum
// phase conversion, matched filtering for signal detection, and steady-state
// initial-condition computation for second-order-section (SOS) filters
// (sosfilt_zi).

use crate::blocks::convolve_range;
use crate::error::{SignalError, SignalResult};
use scirs2_core::ndarray::Array2;
use scirs2_core::numeric::Complex64;
use scirs2_core::numeric::{Float, NumCast, Zero};
use scirs2_core::parallel_ops::num_threads;
use std::fmt::Debug;

#[allow(unused_imports)]
/// Apply a digital filter forward and backward to a signal (zero-phase filtering)
///
/// This function applies the filter forwards, then backwards to achieve zero-phase
/// distortion. The result has zero phase delay but twice the filter order.
/// This is equivalent to MATLAB's filtfilt function.
///
/// # Arguments
///
/// * `b` - Numerator coefficients
/// * `a` - Denominator coefficients  
/// * `x` - Input signal
///
/// # Returns
///
/// * Filtered signal with zero phase delay
///
/// Before filtering, the signal is extended at both ends by an odd reflection of up to three times
/// the number of coefficients (`padtype="odd"` in SciPy), and the filter starts in the steady state
/// of the first value; so a constant or slowly varying signal has no transients at its ends.
///
/// # Examples
///
/// ```
/// use scirs2_signal::filter::application::filtfilt;
/// use scirs2_signal::filter::iir::butter;
///
/// // Design a filter and apply it with zero phase delay
/// let (b, a) = butter(4, 0.2, "lowpass").expect("operation should succeed");
/// let signal = vec![1.0, 2.0, 3.0, 2.0, 1.0];
/// let filtered = filtfilt(&b, &a, &signal).expect("operation should succeed");
/// ```
#[allow(dead_code)]
pub fn filtfilt<T>(b: &[f64], a: &[f64], x: &[T]) -> SignalResult<Vec<f64>>
where
    T: Float + NumCast + Debug,
{
    if a.is_empty() || a[0] == 0.0 {
        return Err(SignalError::ValueError(
            "First denominator coefficient cannot be zero".to_string(),
        ));
    }

    // Convert input to f64
    let x_f64: Vec<f64> = x
        .iter()
        .map(|&val| {
            NumCast::from(val).ok_or_else(|| {
                SignalError::ValueError(format!("Could not convert {:?} to f64", val))
            })
        })
        .collect::<SignalResult<Vec<_>>>()?;

    zero_phase(b, a, &x_f64, Continuation::Odd, None)
}

/// Continuation of a signal at both ends before it is filtered forward and backward
#[derive(Debug, Clone, Copy, PartialEq)]
pub(crate) enum Continuation {
    /// Reflection in the point at the end, `2 x[0] - x[k]`
    Odd,
    /// `x[k]`, without the sample at the end
    Even,
    /// `x[k - 1]`, the sample at the end is repeated
    Symmetric,
    /// The value at the end
    Constant,
    /// Zeros
    Zero,
}

/// Filter forward and backward; see [`filtfilt`]
///
/// Without feedback, the samples are computed in blocks if `block` is given.
pub(crate) fn zero_phase(
    b: &[f64],
    a: &[f64],
    x: &[f64],
    continuation: Continuation,
    block: Option<usize>,
) -> SignalResult<Vec<f64>> {
    let taps = a.len().max(b.len());
    if taps == 1 || x.len() < 2 {
        let gain = b.first().copied().unwrap_or(0.0) / a[0];
        return Ok(x.iter().map(|x| x * gain * gain).collect());
    }

    // Reflections cannot be longer than the signal
    let extent = match continuation {
        Continuation::Odd | Continuation::Even => (3 * taps).min(x.len() - 1),
        Continuation::Symmetric => (3 * taps).min(x.len()),
        Continuation::Constant | Continuation::Zero => 3 * taps,
    };
    // Sample k = 1, 2, ... beyond the end; `inside(i)` is sample i counted from that end
    let beyond = |k: usize, inside: &dyn Fn(usize) -> f64| match continuation {
        Continuation::Odd => 2.0 * inside(0) - inside(k),
        Continuation::Even => inside(k),
        Continuation::Symmetric => inside(k - 1),
        Continuation::Constant => inside(0),
        Continuation::Zero => 0.0,
    };
    let before = (1..=extent).rev().map(|k| beyond(k, &|i| x[i]));
    let after = (1..=extent).map(|k| beyond(k, &|i| x[x.len() - 1 - i]));
    let mut y: Vec<f64> = before.chain(x.iter().copied()).chain(after).collect();

    // Filter forward and backward, each time from the steady state for the first value
    let (b, a) = normalized(b, a);
    let steady = steady_state(&b, &a)?;
    for _ in 0..2 {
        let start = y[0];
        let state = steady.iter().map(|z| z * start).collect();
        y = filter_blocks(&b, &a, &y, state, block)?;
        y.reverse();
    }

    Ok(y[extent..extent + x.len()].to_vec())
}

/// [`filter_from`], in blocks if a block size is given and the filter has no feedback
fn filter_blocks(
    b: &[f64],
    a: &[f64],
    x: &[f64],
    state: Vec<f64>,
    block: Option<usize>,
) -> SignalResult<Vec<f64>> {
    if block.is_none() || a[1..].iter().any(|c| *c != 0.0) {
        return Ok(filter_from(b, a, x, state));
    }
    let mut y = convolve_range(x, b, 0..x.len(), block)?;
    for (y, z) in y.iter_mut().zip(state) {
        *y += z;
    }
    Ok(y)
}

/// [`lfilter`] with the samples computed in blocks, if the filter has no feedback
///
/// Each output of a recursive filter depends on all outputs before it, therefore such a filter runs
/// over the whole signal once.
pub(crate) fn lfilter_blocks(
    b: &[f64],
    a: &[f64],
    x: &[f64],
    block: usize,
) -> SignalResult<Vec<f64>> {
    if b.is_empty() || a.is_empty() || a[0] == 0.0 {
        return Err(SignalError::ValueError(
            "The filter needs a numerator and a first denominator coefficient that is not zero"
                .to_string(),
        ));
    }
    let (b, a) = normalized(b, a);
    let state = vec![0.0; a.len() - 1];
    filter_blocks(&b, &a, x, state, Some(block))
}

/// Block size for [`lfilter_blocks`]: the given one, or one block per thread
pub(crate) fn block_size(n: usize, given: Option<usize>) -> usize {
    given.unwrap_or_else(|| n.div_ceil(num_threads().max(1)).max(1024))
}

/// Apply a digital filter to a signal (direct form II transposed)
///
/// This function implements the standard direct form II transposed structure
/// for applying IIR and FIR filters. It performs causal filtering with the
/// inherent group delay of the filter.
///
/// # Arguments
///
/// * `b` - Numerator coefficients
/// * `a` - Denominator coefficients
/// * `x` - Input signal
///
/// # Returns
///
/// * Filtered signal
///
/// # Examples
///
/// ```
/// use scirs2_signal::filter::application::lfilter;
/// use scirs2_signal::filter::iir::butter;
///
/// // Design a filter and apply it to a signal
/// let (b, a) = butter(4, 0.2, "lowpass").expect("operation should succeed");
/// let signal = vec![1.0, 2.0, 3.0, 2.0, 1.0];
/// let filtered = lfilter(&b, &a, &signal).expect("operation should succeed");
/// ```
#[allow(dead_code)]
pub fn lfilter<T>(b: &[f64], a: &[f64], x: &[T]) -> SignalResult<Vec<f64>>
where
    T: Float + NumCast + Debug,
{
    if a.is_empty() || a[0] == 0.0 {
        return Err(SignalError::ValueError(
            "First denominator coefficient cannot be zero".to_string(),
        ));
    }

    let (b, a) = normalized(b, a);

    // Convert input to f64
    let x_f64: Vec<f64> = x
        .iter()
        .map(|&val| {
            NumCast::from(val).ok_or_else(|| {
                SignalError::ValueError(format!("Could not convert {:?} to f64", val))
            })
        })
        .collect::<SignalResult<Vec<_>>>()?;

    let state = vec![0.0; a.len() - 1];
    Ok(filter_from(&b, &a, &x_f64, state))
}

/// Coefficients divided by `a[0]` and filled up with zeros to the same length
fn normalized(b: &[f64], a: &[f64]) -> (Vec<f64>, Vec<f64>) {
    let length = a.len().max(b.len());
    let extend = |c: &[f64]| {
        let mut c: Vec<f64> = c.iter().map(|value| value / a[0]).collect();
        c.resize(length, 0.0);
        c
    };
    (extend(b), extend(a))
}

/// Direct form II transposed from the given state, for [`normalized`] coefficients
fn filter_from(b: &[f64], a: &[f64], x: &[f64], mut state: Vec<f64>) -> Vec<f64> {
    x.iter()
        .map(|&x| {
            let y = b[0] * x + state.first().copied().unwrap_or(0.0);
            for j in 0..state.len() {
                let next = state.get(j + 1).copied().unwrap_or(0.0);
                state[j] = b[j + 1] * x + next - a[j + 1] * y;
            }
            y
        })
        .collect()
}

/// State of [`filter_from`] after a constant input of 1 for a long time
///
/// The output is then the gain `g = sum(b) / sum(a)`, and `z[j] = b[j + 1] - a[j + 1] g + z[j + 1]`.
fn steady_state(b: &[f64], a: &[f64]) -> SignalResult<Vec<f64>> {
    let sum: f64 = a.iter().sum();
    let size: f64 = a.iter().map(|c| c.abs()).sum();
    if sum.abs() <= f64::EPSILON * size {
        return Err(SignalError::ValueError(
            "The filter has a pole at z = 1 and therefore no steady state".to_string(),
        ));
    }
    let gain = b.iter().sum::<f64>() / sum;
    let mut state = vec![0.0; a.len() - 1];
    let mut next = 0.0;
    for j in (0..state.len()).rev() {
        next += b[j + 1] - a[j + 1] * gain;
        state[j] = next;
    }
    Ok(state)
}

/// Convert a filter to minimum phase
///
/// A minimum phase filter has all its zeros inside the unit circle (discrete-time)
/// or with negative real parts (continuous-time). This function converts any filter
/// to its minimum phase equivalent while preserving the magnitude response.
///
/// # Arguments
///
/// * `b` - Numerator coefficients of the filter
/// * `discrete_time` - True for discrete-time systems, false for continuous-time
///
/// # Returns
///
/// * Minimum phase filter coefficients
///
/// # Examples
///
/// ```
/// use scirs2_signal::filter::application::minimum_phase;
///
/// // Convert a filter to minimum phase
/// let b = vec![1.0, -2.0, 1.0]; // (z-1)^2, both zeros are on the unit circle
/// let b_min = minimum_phase(&b, true).expect("operation should succeed");
/// ```
#[allow(dead_code)]
pub fn minimum_phase(b: &[f64], discretetime: bool) -> SignalResult<Vec<f64>> {
    if b.is_empty() {
        return Err(SignalError::ValueError(
            "Filter coefficients cannot be empty".to_string(),
        ));
    }

    // Leading zeros are a delay, that is, zeros of the filter at infinity: their reflections are
    // zeros at the origin, coefficients of zero at the end.
    let Some(first) = b.iter().position(|c| *c != 0.0) else {
        return Ok(b.to_vec());
    };
    let mut gain = b[first];
    let mut zeros = find_polynomial_roots(b)?;
    for zero in &mut zeros {
        if discretetime {
            // `z - r` and `conj(r) z - 1` have the same absolute value on the unit circle.
            if zero.norm() > 1.0 {
                gain *= zero.norm();
                *zero = 1.0 / zero.conj();
            }
        } else if zero.re > 0.0 {
            // `s - r` and `s + conj(r)` have the same absolute value on the imaginary axis.
            *zero = -zero.conj();
        }
    }
    let mut result: Vec<f64> = crate::poly::from_roots(&zeros)
        .iter()
        .map(|c| c * gain)
        .collect();
    if discretetime {
        result.resize(b.len(), 0.0);
    } else {
        // Without a delay, a leading zero is only a lower degree.
        result.splice(0..0, std::iter::repeat_n(0.0, first));
    }
    Ok(result)
}

/// Compute group delay of a digital filter
///
/// Group delay is the negative derivative of the phase response with respect to frequency.
/// It represents the time delay experienced by different frequency components.
///
/// # Arguments
///
/// * `b` - Numerator coefficients
/// * `a` - Denominator coefficients
/// * `w` - Frequency points (normalized from 0 to π)
///
/// # Returns
///
/// * Group delay in samples at the specified frequencies; 0 where the filter has a zero or a pole on
///   the unit circle
///
/// # Examples
///
/// ```
/// use scirs2_signal::filter::application::group_delay;
/// use scirs2_signal::filter::iir::butter;
///
/// // Compute group delay of a Butterworth filter
/// let (b, a) = butter(4, 0.2, "lowpass").expect("operation should succeed");
/// let frequencies = (0..128).map(|i| std::f64::consts::PI * i as f64 / 127.0).collect::<Vec<_>>();
/// let gd = group_delay(&b, &a, &frequencies).expect("operation should succeed");
/// ```
#[allow(dead_code)]
pub fn group_delay(b: &[f64], a: &[f64], w: &[f64]) -> SignalResult<Vec<f64>> {
    if a.is_empty() || a[0].abs() < 1e-10 {
        return Err(SignalError::ValueError(
            "Invalid denominator coefficients".to_string(),
        ));
    }

    // The delay of a polynomial c in z^-1 is Re(sum k c[k] z^-k / sum c[k] z^-k)
    let delay = |c: &[f64], omega: f64| {
        let zero = Complex64::new(0.0, 0.0);
        let (mut value, mut derivative) = (zero, zero);
        for (k, c) in c.iter().enumerate() {
            let term = Complex64::from_polar(*c, -omega * k as f64);
            value += term;
            derivative += term * k as f64;
        }
        let size: f64 = c.iter().map(|c| c.abs()).sum();
        // A zero on the unit circle: the phase jumps there, the delay is not defined
        (value.norm() > 1e-13 * size).then(|| (derivative / value).re)
    };
    Ok(w.iter()
        .map(|&omega| match (delay(b, omega), delay(a, omega)) {
            (Some(numerator), Some(denominator)) => numerator - denominator,
            _ => 0.0,
        })
        .collect())
}

/// Design a matched filter for detecting a known signal in noise
///
/// A matched filter is optimal for detecting a known signal in the presence of
/// additive white Gaussian noise. It maximizes the signal-to-noise ratio at the
/// output and is widely used in radar, communications, and correlation applications.
///
/// # Arguments
///
/// * `template` - The known signal template to match against
/// * `normalize` - If true, normalize the filter to unit energy
///
/// # Returns
///
/// * Matched filter coefficients (time-reversed and conjugated template)
///
/// # Examples
///
/// ```
/// use scirs2_signal::filter::application::matched_filter;
///
/// // Design a matched filter for a simple pulse
/// let template = vec![1.0, 1.0, 1.0, 0.0, 0.0];
/// let mf = matched_filter(&template, true).expect("operation should succeed");
/// ```
#[allow(dead_code)]
pub fn matched_filter(template: &[f64], normalize: bool) -> SignalResult<Vec<f64>> {
    if template.is_empty() {
        return Err(SignalError::ValueError(
            "Template cannot be empty".to_string(),
        ));
    }

    // Matched filter is the time-reversed (and conjugated for complex signals) _template
    let mut mf: Vec<f64> = template.iter().rev().copied().collect();

    if normalize {
        // Normalize to unit energy
        let energy: f64 = mf.iter().map(|&x| x * x).sum();
        if energy > 1e-10 {
            let norm_factor = 1.0 / energy.sqrt();
            for coeff in &mut mf {
                *coeff *= norm_factor;
            }
        }
    }

    Ok(mf)
}

/// Apply matched filter to detect template in signal
///
/// Applies the matched filter to a signal and returns the correlation output.
/// Peak values in the output indicate potential locations of the template.
///
/// # Arguments
///
/// * `signal` - Input signal to search
/// * `template` - Template to detect
/// * `normalize` - If true, normalize the matched filter
///
/// # Returns
///
/// * Correlation output (same length as input signal)
///
/// # Examples
///
/// ```
/// use scirs2_signal::filter::application::matched_filter_detect;
///
/// let signal = vec![0.0, 0.0, 1.0, 1.0, 1.0, 0.0, 0.0];
/// let template = vec![1.0, 1.0, 1.0];
/// let output = matched_filter_detect(&signal, &template, true).expect("operation should succeed");
/// ```
#[allow(dead_code)]
pub fn matched_filter_detect(
    signal: &[f64],
    template: &[f64],
    normalize: bool,
) -> SignalResult<Vec<f64>> {
    let mf = matched_filter(template, normalize)?;

    // Apply the matched filter using convolution
    let mut output = vec![0.0; signal.len()];

    for i in 0..signal.len() {
        for (j, &coeff) in mf.iter().enumerate() {
            if i >= j {
                output[i] += signal[i - j] * coeff;
            }
        }
    }

    Ok(output)
}

/// Compute steady-state initial conditions for an SOS (cascaded biquad) IIR filter.
///
/// Given a Second-Order-Section representation of an IIR filter, returns the
/// internal Direct-Form-II-Transposed state values that, applied as initial
/// conditions, make the filter behave as if a constant input has been applied
/// for an infinite time prior to the first sample.  This is exactly the SciPy
/// `scipy.signal.sosfilt_zi` semantics.
///
/// # Algorithm
///
/// Each biquad section is normalised so that `a0 = 1`.  For section `i` with
/// coefficients `[b0, b1, b2, 1, a1, a2]` the Direct-Form-II-Transposed
/// state-space matrices are
///
/// ```text
/// A_sys = [[ -a1, 1 ],     B_sys = [ b1 - a1*b0,
///          [ -a2, 0 ]]              b2 - a2*b0 ]ᵀ
/// ```
///
/// Under a unit step the steady-state state vector is
///
/// ```text
/// zi_section = (I - A_sys)⁻¹ · B_sys
/// ```
///
/// `I - A_sys = [[1+a1, -1], [a2, 1]]` has determinant `1 + a1 + a2`, which is
/// also the DC denominator of the section.  The 2×2 system is solved
/// analytically (Cramer's rule) — no allocation of a linear-algebra solver is
/// needed.
///
/// For an SOS *cascade* the input to section `i+1` is the steady-state output
/// of section `i`.  Under a unit step the running gain `g` accumulates as the
/// product of per-section DC gains
/// `(b0 + b1 + b2) / (1 + a1 + a2)` so that `zi[i] = g_i · zi_section_i`,
/// where `g_0 = 1` and
/// `g_{i+1} = g_i · (b0_i + b1_i + b2_i) / (1 + a1_i + a2_i)`.
///
/// # Arguments
///
/// * `sos` - Slice of biquad rows, each `[b0, b1, b2, a0, a1, a2]`.  `a0` may
///   be any non-zero value and is internally normalised to 1.
///
/// # Returns
///
/// `Array2<f64>` of shape `(n_sections, 2)`, where row `i` is the
/// steady-state state `[w1, w2]` for section `i` of the cascade.
///
/// # Errors
///
/// Returns [`SignalError::ValueError`] if
///
/// * `sos` is empty,
/// * any section has `a0 ≈ 0` (cannot be normalised), or
/// * any section has `1 + a1 + a2 ≈ 0` (filter is unstable at DC, so the
///   steady-state response is undefined).
///
/// # Example
///
/// ```
/// use scirs2_signal::filter::application::sosfilt_zi;
///
/// // Allpass / pass-through cascade — initial state must be all zeros.
/// let sos = [[1.0, 0.0, 0.0, 1.0, 0.0, 0.0]];
/// let zi = sosfilt_zi(&sos).expect("valid SOS");
/// assert_eq!(zi.shape(), &[1, 2]);
/// assert!(zi[[0, 0]].abs() < 1e-15);
/// assert!(zi[[0, 1]].abs() < 1e-15);
/// ```
#[allow(dead_code)]
pub fn sosfilt_zi(sos: &[[f64; 6]]) -> SignalResult<Array2<f64>> {
    if sos.is_empty() {
        return Err(SignalError::ValueError(
            "sosfilt_zi: SOS array must contain at least one section".to_string(),
        ));
    }

    let n_sections = sos.len();
    let mut zi = Array2::<f64>::zeros((n_sections, 2));

    // Cumulative DC gain through preceding sections — the steady-state input
    // to section `i` under a unit step at the cascade input.
    let mut scale = 1.0_f64;

    for (i, row) in sos.iter().enumerate() {
        // Normalise the section so that a0 = 1.
        let a0 = row[3];
        if a0.abs() < 1e-30 {
            return Err(SignalError::ValueError(format!(
                "sosfilt_zi: section {i}: a0 ({a0}) must be non-zero"
            )));
        }
        let inv_a0 = 1.0 / a0;
        let b0 = row[0] * inv_a0;
        let b1 = row[1] * inv_a0;
        let b2 = row[2] * inv_a0;
        let a1 = row[4] * inv_a0;
        let a2 = row[5] * inv_a0;

        // Determinant of (I - A_sys) for this biquad section.
        // det = (1 + a1) * 1 - (-1) * a2 = 1 + a1 + a2.
        let det = 1.0 + a1 + a2;
        if det.abs() < 1e-30 {
            return Err(SignalError::ValueError(format!(
                "sosfilt_zi: section {i}: 1 + a1 + a2 ({det}) is zero — \
                 filter has a pole at z = 1, steady-state is undefined"
            )));
        }

        // B_sys for the DF-II-Transposed realisation.
        let bs0 = b1 - a1 * b0;
        let bs1 = b2 - a2 * b0;

        // Solve (I - A_sys) · z = B_sys analytically (Cramer's rule).
        //   I - A_sys = [[1 + a1, -1], [a2, 1]]
        //   z[0] = ( bs0 *  1   - bs1 * (-1) ) / det = (bs0 + bs1) / det
        //   z[1] = ( (1+a1) * bs1 - a2 * bs0 ) / det
        let z0 = (bs0 + bs1) / det;
        let z1 = ((1.0 + a1) * bs1 - a2 * bs0) / det;

        zi[[i, 0]] = scale * z0;
        zi[[i, 1]] = scale * z1;

        // DC gain of this section, used to scale the next section's zi.
        // Numerator at z=1: b0 + b1 + b2.  Denominator at z=1: 1 + a1 + a2.
        let num_dc = b0 + b1 + b2;
        let den_dc = det;
        scale *= num_dc / den_dc;
    }

    Ok(zi)
}

// Helper functions for internal use

/// Evaluate transfer function H(z) = B(z)/A(z) at a frequency
#[allow(dead_code)]
pub fn evaluate_transfer_function(b: &[f64], a: &[f64], w: f64) -> Complex64 {
    let z = Complex64::new(w.cos(), w.sin());

    // Evaluate numerator
    let mut num_val = Complex64::zero();
    for (i, &coeff) in b.iter().enumerate() {
        let power = b.len() - 1 - i;
        num_val += Complex64::new(coeff, 0.0) * z.powi(power as i32);
    }

    // Evaluate denominator
    let mut den_val = Complex64::zero();
    for (i, &coeff) in a.iter().enumerate() {
        let power = a.len() - 1 - i;
        den_val += Complex64::new(coeff, 0.0) * z.powi(power as i32);
    }

    if den_val.norm() < 1e-10 {
        Complex64::new(f64::INFINITY, 0.0)
    } else {
        num_val / den_val
    }
}

/// Find polynomial roots using a simplified iterative method
///
/// This is a basic implementation for demonstration purposes.
/// Production code would use more robust algorithms like Jenkins-Traub or eigenvalue methods.
#[allow(dead_code)]
pub fn find_polynomial_roots(coeffs: &[f64]) -> SignalResult<Vec<Complex64>> {
    crate::poly::roots(coeffs)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Apply a Direct-Form-II-Transposed SOS cascade to `input`, starting from
    /// the supplied per-section initial state `zi` (shape `(n_sections, 2)`).
    /// Returns the output sequence.  Used purely to validate `sosfilt_zi`
    /// against simulation; mirrors the kernel inside
    /// `streaming::ws78_block_filter::StatefulIirFilter`.
    fn simulate_sosfilt(sos: &[[f64; 6]], zi: &Array2<f64>, input: &[f64]) -> Vec<f64> {
        let n = input.len();
        let mut buf = input.to_vec();
        let mut state: Vec<[f64; 2]> = (0..sos.len()).map(|i| [zi[[i, 0]], zi[[i, 1]]]).collect();

        for (sec_idx, row) in sos.iter().enumerate() {
            let inv_a0 = 1.0 / row[3];
            let b0 = row[0] * inv_a0;
            let b1 = row[1] * inv_a0;
            let b2 = row[2] * inv_a0;
            let a1 = row[4] * inv_a0;
            let a2 = row[5] * inv_a0;

            let st = &mut state[sec_idx];
            for k in 0..n {
                let xv = buf[k];
                let w1 = st[0];
                let w2 = st[1];
                let y = b0 * xv + w1;
                st[0] = b1 * xv - a1 * y + w2;
                st[1] = b2 * xv - a2 * y;
                buf[k] = y;
            }
        }
        buf
    }

    /// Section DC gain helper.
    fn section_dc_gain(row: &[f64; 6]) -> f64 {
        let inv_a0 = 1.0 / row[3];
        let num = (row[0] + row[1] + row[2]) * inv_a0;
        let den = 1.0 + row[4] * inv_a0 + row[5] * inv_a0;
        num / den
    }

    #[test]
    fn test_sosfilt_zi_allpass_identity() {
        // Pure pass-through biquad: y[n] = x[n].  Steady-state state must be
        // exactly zero in both delays.
        let sos = [[1.0_f64, 0.0, 0.0, 1.0, 0.0, 0.0]];
        let zi = sosfilt_zi(&sos).expect("allpass should succeed");
        assert_eq!(zi.shape(), &[1, 2]);
        assert!(zi[[0, 0]].abs() < 1e-15, "zi[0,0] = {}", zi[[0, 0]]);
        assert!(zi[[0, 1]].abs() < 1e-15, "zi[0,1] = {}", zi[[0, 1]]);
    }

    #[test]
    fn test_sosfilt_zi_constant_gain() {
        // y[n] = 2 * x[n].  Delays carry no information, so zi is zero, but
        // the cascade gain through this section is 2 (relevant for cascades).
        let sos = [[2.0_f64, 0.0, 0.0, 1.0, 0.0, 0.0]];
        let zi = sosfilt_zi(&sos).expect("gain section should succeed");
        assert!(zi[[0, 0]].abs() < 1e-15);
        assert!(zi[[0, 1]].abs() < 1e-15);

        // Steady-state check via simulation: with x = 1 forever, y = 2.
        let x = vec![1.0_f64; 16];
        let y = simulate_sosfilt(&sos, &zi, &x);
        for (k, &yi) in y.iter().enumerate() {
            assert!((yi - 2.0).abs() < 1e-12, "y[{k}] = {yi}, expected 2.0");
        }
    }

    #[test]
    fn test_sosfilt_zi_first_order_lowpass_padded() {
        // First-order lowpass padded as a biquad:
        //   b = [0.5, 0.5, 0],  a = [1, -0.5, 0]
        // Hand-computed steady-state: zi = [1.5, 0.0].
        let sos = [[0.5_f64, 0.5, 0.0, 1.0, -0.5, 0.0]];
        let zi = sosfilt_zi(&sos).expect("lowpass should succeed");
        assert!(
            (zi[[0, 0]] - 1.5).abs() < 1e-12,
            "zi[0,0] = {}, expected 1.5",
            zi[[0, 0]]
        );
        assert!(
            zi[[0, 1]].abs() < 1e-12,
            "zi[0,1] = {}, expected 0",
            zi[[0, 1]]
        );

        // Empirical: feeding x = 1 forever should give a constant y = DC gain
        // with no transient.  DC gain = (0.5+0.5)/(1-0.5) = 2.0.
        let x = vec![1.0_f64; 32];
        let y = simulate_sosfilt(&sos, &zi, &x);
        for (k, &yi) in y.iter().enumerate() {
            assert!((yi - 2.0).abs() < 1e-12, "y[{k}] = {yi}, expected 2.0");
        }
    }

    #[test]
    fn test_sosfilt_zi_steady_state_no_transient() {
        // A non-trivial second-order section with both b and a coefficients
        // populated.  This is the canonical SciPy validation: feeding a
        // step input pre-loaded with sosfilt_zi must produce a step response
        // equal to the section's DC gain at every sample (no transient).
        let sos = [[0.0675_f64, 0.135, 0.0675, 1.0, -1.143, 0.413]];
        let zi = sosfilt_zi(&sos).expect("Butterworth-like section");

        let dc_gain = section_dc_gain(&sos[0]);

        let x = vec![1.0_f64; 64];
        let y = simulate_sosfilt(&sos, &zi, &x);
        for (k, &yi) in y.iter().enumerate() {
            assert!(
                (yi - dc_gain).abs() < 1e-10,
                "y[{k}] = {yi}, expected {dc_gain} (no-transient property violated)"
            );
        }
    }

    #[test]
    fn test_sosfilt_zi_multi_section_cascade() {
        // Two-biquad cascade.  Verifies (a) the per-section state is correct,
        // and (b) the gain-propagation `scale *= dc_gain_i` rule is right by
        // checking the cascade output equals the product of section DC gains
        // when fed a unit step pre-loaded with zi.
        let sos: [[f64; 6]; 2] = [
            [0.5, 0.5, 0.0, 1.0, -0.5, 0.0],    // DC gain = 2.0
            [0.25, 0.0, 0.25, 1.0, -0.5, 0.25], // arbitrary stable 2nd-order
        ];
        let zi = sosfilt_zi(&sos).expect("multi-section should succeed");
        assert_eq!(zi.shape(), &[2, 2]);

        // Cascade DC gain = product of per-section DC gains.
        let g0 = section_dc_gain(&sos[0]);
        let g1 = section_dc_gain(&sos[1]);
        let cascade_dc = g0 * g1;

        // Sanity: section 0's zi matches a single-section computation.
        let zi_solo0 = sosfilt_zi(&[sos[0]]).expect("single section");
        assert!((zi[[0, 0]] - zi_solo0[[0, 0]]).abs() < 1e-12);
        assert!((zi[[0, 1]] - zi_solo0[[0, 1]]).abs() < 1e-12);

        // Section 1's zi is g0 times the standalone result for section 1
        // (because the steady-state input to section 1 is g0).
        let zi_solo1 = sosfilt_zi(&[sos[1]]).expect("single section");
        assert!(
            (zi[[1, 0]] - g0 * zi_solo1[[0, 0]]).abs() < 1e-12,
            "cascade scaling broken at zi[1,0]: got {}, expected {}",
            zi[[1, 0]],
            g0 * zi_solo1[[0, 0]]
        );
        assert!(
            (zi[[1, 1]] - g0 * zi_solo1[[0, 1]]).abs() < 1e-12,
            "cascade scaling broken at zi[1,1]: got {}, expected {}",
            zi[[1, 1]],
            g0 * zi_solo1[[0, 1]]
        );

        // Steady-state: feeding x = 1 with zi pre-loaded must produce
        // y = cascade_dc at every sample.
        let x = vec![1.0_f64; 48];
        let y = simulate_sosfilt(&sos, &zi, &x);
        for (k, &yi) in y.iter().enumerate() {
            assert!(
                (yi - cascade_dc).abs() < 1e-10,
                "y[{k}] = {yi}, expected {cascade_dc}"
            );
        }
    }

    #[test]
    fn test_sosfilt_zi_a0_normalization() {
        // The section is the same lowpass as `test_sosfilt_zi_first_order_lowpass_padded`
        // but every coefficient is scaled by 3.0 (so a0 = 3.0).  After
        // normalisation the result must match the unscaled case.
        let sos_scaled = [[1.5_f64, 1.5, 0.0, 3.0, -1.5, 0.0]];
        let zi = sosfilt_zi(&sos_scaled).expect("scaled section should succeed");
        assert!((zi[[0, 0]] - 1.5).abs() < 1e-12);
        assert!(zi[[0, 1]].abs() < 1e-12);
    }

    #[test]
    fn test_sosfilt_zi_empty_error() {
        let sos: [[f64; 6]; 0] = [];
        let r = sosfilt_zi(&sos);
        assert!(r.is_err(), "empty SOS must return Err");
    }

    #[test]
    fn test_sosfilt_zi_zero_a0_error() {
        let sos = [[1.0_f64, 0.0, 0.0, 0.0, 0.0, 0.0]];
        let r = sosfilt_zi(&sos);
        assert!(r.is_err(), "a0 == 0 must return Err");
    }

    #[test]
    fn test_sosfilt_zi_dc_singular_error() {
        // 1 + a1 + a2 = 0 — the filter has a pole at z = 1, so DC is
        // unbounded.  sosfilt_zi must reject this.
        let sos = [[0.5_f64, 0.0, 0.0, 1.0, -1.5, 0.5]];
        // Confirm the singularity: 1 + (-1.5) + 0.5 = 0.
        let r = sosfilt_zi(&sos);
        assert!(r.is_err(), "DC-singular section must return Err");
    }

    #[test]
    fn test_sosfilt_zi_scipy_no_transient_property() {
        // Definitive scipy-equivalence test (matches the `_lfilter_zi` /
        // `sosfilt_zi` validation in scipy.signal): under a unit step input
        // pre-loaded with the state returned by `sosfilt_zi`, the cascade
        // output must equal the cascade DC gain at every sample with no
        // transient at the start.
        //
        // The two biquads below are stable second-order sections with the
        // shape produced by typical IIR lowpass designs (Butterworth-style:
        // numerator [1, 2, 1] before scaling, complex-conjugate pole pairs
        // inside the unit circle, paired so each section has a positive
        // real DC denominator).  The numerical values are *not* a verbatim
        // SciPy butter() output — what's tested is the *property* SciPy uses
        // to validate sosfilt_zi.
        let sos: [[f64; 6]; 2] = [
            [
                0.010_232_952_984_399_8,
                0.020_465_905_968_799_6,
                0.010_232_952_984_399_8,
                1.0,
                -0.532_075_368_338_206,
                0.141_421_356_237_309_5,
            ],
            [
                1.0,
                2.0,
                1.0,
                1.0,
                -0.717_654_792_862_181_7,
                0.533_314_732_287_267_8,
            ],
        ];

        let zi = sosfilt_zi(&sos).expect("4th-order biquad cascade");
        assert_eq!(zi.shape(), &[2, 2]);

        // Compute the cascade's true DC gain analytically from the
        // coefficients; this is the value the no-transient step response
        // must equal at every sample.
        let g0 = section_dc_gain(&sos[0]);
        let g1 = section_dc_gain(&sos[1]);
        let cascade_dc = g0 * g1;
        assert!(
            cascade_dc.is_finite(),
            "cascade DC gain must be finite, got {cascade_dc}"
        );

        // Steady-state property: the simulated step response, primed with
        // sosfilt_zi, must equal cascade_dc at every sample (no transient).
        let x = vec![1.0_f64; 128];
        let y = simulate_sosfilt(&sos, &zi, &x);
        for (k, &yi) in y.iter().enumerate() {
            assert!(
                (yi - cascade_dc).abs() < 1e-10,
                "biquad cascade primed with sosfilt_zi must produce a \
                 transient-free step response: y[{k}] = {yi}, expected {cascade_dc}"
            );
        }

        // Also: zi values should be finite and non-zero (the filter has
        // genuine internal state).
        for (i, j) in [(0, 0), (0, 1), (1, 0), (1, 1)] {
            assert!(
                zi[[i, j]].is_finite(),
                "zi[{i},{j}] is non-finite: {}",
                zi[[i, j]]
            );
        }
        // Section 0 has non-trivial state (zi[0,*] should not all be zero).
        assert!(zi[[0, 0]].abs() > 1e-6 || zi[[0, 1]].abs() > 1e-6);
    }
}
