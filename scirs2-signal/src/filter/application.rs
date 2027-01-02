// Filter application and signal processing functions
//
// This module provides functions for applying filters to signals including
// forward-backward filtering (filtfilt), direct filtering (lfilter), minimum
// phase conversion, matched filtering for signal detection, and steady-state
// initial-condition computation for second-order-section (SOS) filters
// (sosfilt_zi).

use crate::error::{SignalError, SignalResult};
use scirs2_core::ndarray::Array2;
use scirs2_core::numeric::Complex64;
use scirs2_core::numeric::{Float, NumCast, Zero};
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

    let n = x.len();
    let taps = a.len().max(b.len());
    if taps == 1 || n < 2 {
        let gain = b.first().copied().unwrap_or(0.0) / a[0];
        let mut out = Vec::with_capacity(n);
        for &val in x {
            let v: f64 = NumCast::from(val).ok_or_else(|| {
                SignalError::ValueError(format!("Could not convert {:?} to f64", val))
            })?;
            out.push(v * gain * gain);
        }
        return Ok(out);
    }

    // Build the odd-reflected padded buffer in a single pre-sized allocation:
    // [before (extent), x (n), after (extent)].
    let extent = (3 * taps).min(n - 1);
    let mut y = Vec::with_capacity(n + 2 * extent);
    y.resize(extent, 0.0);
    for &val in x {
        let v: f64 = NumCast::from(val).ok_or_else(|| {
            SignalError::ValueError(format!("Could not convert {:?} to f64", val))
        })?;
        y.push(v);
    }
    let first = y[extent];
    let last = y[extent + n - 1];
    for i in 0..extent {
        y[i] = 2.0 * first - y[2 * extent - i];
    }
    for i in 0..extent {
        y.push(2.0 * last - y[extent + n - 2 - i]);
    }

    // Filter forward and backward, reusing a single state buffer.
    // Pure finite FIR uses a pre-allocated ping-pong buffer so the 8-lane
    // steady-state loop keeps non-aliasing forward slice access; IIR runs
    // directly in place on `y`.
    let (b, a) = normalized(b, a);
    let steady = steady_state(&b, &a)?;
    let mut state = vec![0.0; steady.len()];
    let mut scratch = if b.len() >= 2 && a[1..].iter().all(|&c| c == 0.0) {
        vec![0.0; y.len()]
    } else {
        Vec::new()
    };
    for _ in 0..2 {
        let start = y[0];
        for (dst, &z) in state.iter_mut().zip(&steady) {
            *dst = z * start;
        }
        if !scratch.is_empty() && fir_can_use_fast_path(&b, &a, &y, &state) {
            filter_fir_out_of_place(&b, &y, &mut scratch, &mut state);
            std::mem::swap(&mut y, &mut scratch);
        } else {
            filter_from_in_place(&b, &a, &mut y, &mut state);
        }
        y.reverse();
    }

    y.copy_within(extent..extent + n, 0);
    y.truncate(n);
    Ok(y)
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

    let mut buf = Vec::with_capacity(x.len());
    for &val in x {
        let v: f64 = NumCast::from(val).ok_or_else(|| {
            SignalError::ValueError(format!("Could not convert {:?} to f64", val))
        })?;
        buf.push(v);
    }

    let mut state = vec![0.0; a.len() - 1];
    if fir_can_use_fast_path(&b, &a, &buf, &state) {
        let mut out = vec![0.0; buf.len()];
        filter_fir_out_of_place(&b, &buf, &mut out, &mut state);
        return Ok(out);
    }
    filter_from_in_place(&b, &a, &mut buf, &mut state);
    Ok(buf)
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

/// Checks whether an all-zero denominator (`a[1..] == 0.0`) filter can use the
/// direct reverse-tap FIR fast path while preserving exact IEEE-754 outputs.
///
/// The magnitude bound guarantees every intermediate accumulation and output
/// remains finite, so omitting `- 0.0 * y` cannot miss a `0.0 * inf = NaN`.
fn fir_can_use_fast_path(b: &[f64], a: &[f64], x: &[f64], state: &[f64]) -> bool {
    if b.len() < 2 || !a[1..].iter().all(|&c| c == 0.0) {
        return false;
    }
    let b_l1: f64 = b.iter().map(|c| c.abs()).sum();
    if !b_l1.is_finite() {
        return false;
    }
    let quarter_max = f64::MAX * 0.25;
    if !state.iter().all(|s| s.abs() <= quarter_max) {
        return false;
    }
    let safe_x = if b_l1 == 0.0 {
        f64::MAX
    } else {
        (quarter_max / b_l1).min(f64::MAX)
    };
    x.iter().all(|v| v.abs() <= safe_x)
}

/// Out-of-place FIR pass matching Direct Form II Transposed in exact IEEE-754 order.
///
/// The prefix `0..m - 1` runs scalar DF-II-T to drain initial `state`; the
/// steady-state region `m - 1..n` evaluates 8 consecutive output samples per
/// block in exact reverse tap order (`k = m - 1` down to `0`) over non-aliasing
/// slices so LLVM can vectorize without per-tap bounds checks.
/// Callers must not read `state` after this function returns.
fn filter_fir_out_of_place(b: &[f64], x: &[f64], y: &mut [f64], state: &mut [f64]) {
    let m = b.len();
    let n = x.len();
    let prefix = n.min(m - 1);
    let b0 = b[0];
    let last = state.len() - 1;
    let b_tail = &b[1..=last];
    let b_last = b[last + 1];

    for i in 0..prefix {
        let xv = x[i];
        let yv = b0 * xv + state[0];
        for j in 0..last {
            state[j] = b_tail[j] * xv + state[j + 1];
        }
        state[last] = b_last * xv + 0.0;
        y[i] = yv;
    }

    if n < m {
        return;
    }

    let mut i = m - 1;
    while i + 8 <= n {
        let mut acc = [0.0_f64; 8];
        let window = &x[i - (m - 1)..i + 8];
        for (&bk, src) in b.iter().rev().zip(window.windows(8)) {
            for lane in 0..8 {
                acc[lane] += bk * src[lane];
            }
        }
        y[i..i + 8].copy_from_slice(&acc);
        i += 8;
    }
    while i < n {
        let mut acc = 0.0_f64;
        for (&bk, &xv) in b.iter().rev().zip(&x[i - (m - 1)..=i]) {
            acc += bk * xv;
        }
        y[i] = acc;
        i += 1;
    }
}

/// Fixed-order in-place Direct Form II Transposed pass with stack-resident state.
fn df2t_fixed_in_place<const ORDER: usize>(
    b: &[f64],
    a: &[f64],
    buf: &mut [f64],
    state: &mut [f64],
) {
    let b0 = b[0];
    let mut b_tail = [0.0_f64; ORDER];
    let mut a_tail = [0.0_f64; ORDER];
    let mut s = [0.0_f64; ORDER];
    b_tail.copy_from_slice(&b[1..=ORDER]);
    a_tail.copy_from_slice(&a[1..=ORDER]);
    s.copy_from_slice(&state[..ORDER]);

    for sample in buf.iter_mut() {
        let xv = *sample;
        let yv = b0 * xv + s[0];
        for j in 0..(ORDER - 1) {
            s[j] = b_tail[j] * xv + s[j + 1] - a_tail[j] * yv;
        }
        s[ORDER - 1] = b_tail[ORDER - 1] * xv + 0.0 - a_tail[ORDER - 1] * yv;
        *sample = yv;
    }

    state[..ORDER].copy_from_slice(&s);
}

/// Direct form II transposed in place from the given state, for [`normalized`] coefficients.
fn filter_from_in_place(b: &[f64], a: &[f64], buf: &mut [f64], state: &mut [f64]) {
    let order = state.len();
    if order == 0 {
        let b0 = b[0];
        for sample in buf.iter_mut() {
            *sample = b0 * *sample + 0.0;
        }
        return;
    }

    match order {
        1 => df2t_fixed_in_place::<1>(b, a, buf, state),
        2 => df2t_fixed_in_place::<2>(b, a, buf, state),
        3 => df2t_fixed_in_place::<3>(b, a, buf, state),
        4 => df2t_fixed_in_place::<4>(b, a, buf, state),
        5 => df2t_fixed_in_place::<5>(b, a, buf, state),
        6 => df2t_fixed_in_place::<6>(b, a, buf, state),
        7 => df2t_fixed_in_place::<7>(b, a, buf, state),
        8 => df2t_fixed_in_place::<8>(b, a, buf, state),
        _ => {
            let b0 = b[0];
            let last = order - 1;
            let b_tail = &b[1..=last];
            let a_tail = &a[1..=last];
            let b_last = b[order];
            let a_last = a[order];
            for sample in buf.iter_mut() {
                let xv = *sample;
                let yv = b0 * xv + state[0];
                for j in 0..last {
                    state[j] = b_tail[j] * xv + state[j + 1] - a_tail[j] * yv;
                }
                state[last] = b_last * xv + 0.0 - a_last * yv;
                *sample = yv;
            }
        }
    }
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

    /// Textbook scalar DF-II-T reference matching the original `filter_from`
    /// loop operation-for-operation, used to verify bit-exact parity across
    /// FIR, fixed-order IIR (1..=8), general IIR (> 8), and edge cases.
    fn reference_df2t(b: &[f64], a: &[f64], x: &[f64], mut state: Vec<f64>) -> Vec<f64> {
        let len = a.len().max(b.len());
        let mut bn: Vec<f64> = b.iter().map(|v| v / a[0]).collect();
        bn.resize(len, 0.0);
        let mut an: Vec<f64> = a.iter().map(|v| v / a[0]).collect();
        an.resize(len, 0.0);
        if state.len() < len - 1 {
            state.resize(len - 1, 0.0);
        }
        x.iter()
            .map(|&xv| {
                let y = bn[0] * xv + state.first().copied().unwrap_or(0.0);
                for j in 0..state.len() {
                    let next = state.get(j + 1).copied().unwrap_or(0.0);
                    state[j] = bn[j + 1] * xv + next - an[j + 1] * y;
                }
                y
            })
            .collect()
    }

    fn assert_bits_eq(actual: &[f64], expected: &[f64], label: &str) {
        assert_eq!(actual.len(), expected.len(), "{label}: length mismatch");
        for (i, (&a, &e)) in actual.iter().zip(expected.iter()).enumerate() {
            if e.is_nan() {
                assert!(a.is_nan(), "{label}[{i}]: expected NaN, got {a}");
            } else {
                assert_eq!(
                    a.to_bits(),
                    e.to_bits(),
                    "{label}[{i}]: got {a:e} (0x{:016x}), expected {e:e} (0x{:016x})",
                    a.to_bits(),
                    e.to_bits()
                );
            }
        }
    }

    #[test]
    fn test_lfilter_fir_bit_exact_across_taps_and_lengths() {
        for &ntaps in &[1usize, 2, 3, 4, 5, 7, 8, 9, 16, 41, 64] {
            // Deliberately asymmetric taps so tap-order reversals fail immediately.
            let b: Vec<f64> = (0..ntaps)
                .map(|k| ((k as f64 + 1.0) * 0.271).sin() * 0.3 + (k as f64) * 1e-3)
                .collect();
            for &n in &[0usize, 1, 2, 7, 8, 9, 15, 16, 17, 63, 64, 65, 131] {
                let x: Vec<f64> = (0..n)
                    .map(|i| ((i as f64) * 0.19).cos() - 0.4 * ((i as f64) * 0.73).sin())
                    .collect();
                let got = lfilter(&b, &[1.0], &x).expect("lfilter FIR");
                let exp = reference_df2t(&b, &[1.0], &x, vec![0.0; ntaps - 1]);
                assert_bits_eq(&got, &exp, &format!("fir ntaps={ntaps} n={n}"));
            }
        }
        // Non-unit a[0] and trailing zero denominator entries.
        let b = [0.1, -0.3, 0.7, 0.2, -0.05];
        let a = [2.5, 0.0, 0.0];
        let x: Vec<f64> = (0..45).map(|i| (i as f64) * 0.25 - 5.0).collect();
        let got = lfilter(&b, &a, &x).expect("lfilter FIR scaled a0");
        let exp = reference_df2t(&b, &a, &x, vec![0.0; 4]);
        assert_bits_eq(&got, &exp, "fir scaled a0");
    }

    #[test]
    fn test_lfilter_iir_bit_exact_fixed_and_general_orders() {
        let x: Vec<f64> = (0..97)
            .map(|i| ((i as f64) * 0.13).sin() + 0.5 * ((i as f64) * 0.47).cos())
            .collect();
        for order in [1usize, 2, 3, 4, 5, 6, 7, 8, 9, 10, 12] {
            let mut b = vec![0.0; order + 1];
            let mut a = vec![0.0; order + 1];
            b[0] = 0.25;
            a[0] = 1.5; // non-unit a[0]
            for k in 1..=order {
                b[k] = 0.08 / (k as f64) * if k % 2 == 0 { 1.0 } else { -1.0 };
                a[k] = 0.05 / (k as f64) * if k % 2 == 0 { -1.0 } else { 1.0 };
            }
            let got = lfilter(&b, &a, &x).expect("lfilter IIR");
            let exp = reference_df2t(&b, &a, &x, vec![0.0; order]);
            assert_bits_eq(&got, &exp, &format!("iir order={order}"));
        }
    }

    #[test]
    fn test_filtfilt_bit_exact_fir_iir_and_short_signals() {
        let reference_filtfilt = |b: &[f64], a: &[f64], x: &[f64]| -> Vec<f64> {
            let taps = a.len().max(b.len());
            if taps == 1 || x.len() < 2 {
                let gain = b.first().copied().unwrap_or(0.0) / a[0];
                return x.iter().map(|v| v * gain * gain).collect();
            }
            let extent = (3 * taps).min(x.len() - 1);
            let (first, last) = (x[0], x[x.len() - 1]);
            let before = x[1..=extent].iter().rev().map(|v| 2.0 * first - v);
            let after = x[x.len() - 1 - extent..x.len() - 1]
                .iter()
                .rev()
                .map(|v| 2.0 * last - v);
            let mut y: Vec<f64> = before.chain(x.iter().copied()).chain(after).collect();
            let (bn, an) = normalized(b, a);
            let steady = steady_state(&bn, &an).expect("steady");
            for _ in 0..2 {
                let start = y[0];
                let st: Vec<f64> = steady.iter().map(|z| z * start).collect();
                y = reference_df2t(&bn, &an, &y, st);
                y.reverse();
            }
            y[extent..extent + x.len()].to_vec()
        };

        let b_fir = [0.05, 0.15, 0.35, 0.25, 0.12, 0.08];
        let a_fir = [1.0];
        let b_iir = [0.1, 0.2, 0.2, 0.1, 0.05];
        let a_iir = [1.25, -0.4, 0.15, -0.04, 0.01];

        for &n in &[0usize, 1, 2, 3, 7, 16, 48, 129] {
            let x: Vec<f64> = (0..n).map(|i| ((i as f64) * 0.21).sin() + 1.5).collect();
            let got_fir = filtfilt(&b_fir, &a_fir, &x).expect("filtfilt FIR");
            let exp_fir = reference_filtfilt(&b_fir, &a_fir, &x);
            assert_bits_eq(&got_fir, &exp_fir, &format!("filtfilt fir n={n}"));

            let got_iir = filtfilt(&b_iir, &a_iir, &x).expect("filtfilt IIR");
            let exp_iir = reference_filtfilt(&b_iir, &a_iir, &x);
            assert_bits_eq(&got_iir, &exp_iir, &format!("filtfilt iir n={n}"));
        }

        // Single-tap gain fast path and f32 generic conversion.
        let x_f32 = [1.0_f32, -2.5, 3.25, 0.5, 4.0];
        let got_gain = filtfilt(&[3.0], &[2.0], &x_f32).expect("taps==1");
        let x_f64: Vec<f64> = x_f32.iter().map(|&v| v as f64).collect();
        let exp_gain = reference_filtfilt(&[3.0], &[2.0], &x_f64);
        assert_bits_eq(&got_gain, &exp_gain, "filtfilt taps==1 f32");
    }

    #[test]
    fn test_lfilter_fir_edge_values_signed_zero_overflow_nonfinite() {
        let b = [0.25, 0.5, 0.25, 0.125];
        let a = [1.0];

        // Signed zeros and subnormals.
        let special = [
            -0.0, 0.0, -0.0, 5e-324, -5e-324, 0.0, -0.0, 1e-308, -0.0, 0.0,
        ];
        let got = lfilter(&b, &a, &special).expect("special");
        let exp = reference_df2t(&b, &a, &special, vec![0.0; 3]);
        assert_bits_eq(&got, &exp, "fir signed zero + subnormals");

        // Non-finite inputs must fall back to exact DF-II-T so `- 0.0 * inf = NaN` matches.
        let nonfinite = [
            1.0,
            2.0,
            f64::INFINITY,
            3.0,
            f64::NAN,
            4.0,
            f64::NEG_INFINITY,
            5.0,
            6.0,
            7.0,
        ];
        let got_nf = lfilter(&b, &a, &nonfinite).expect("nonfinite");
        let exp_nf = reference_df2t(&b, &a, &nonfinite, vec![0.0; 3]);
        assert_bits_eq(&got_nf, &exp_nf, "fir nonfinite");

        // Finite inputs whose weighted sum overflows to infinity must also fall back
        // so `- 0.0 * inf = NaN` propagation matches DF-II-T.
        let huge_b = [10.0, 10.0, 10.0];
        let huge_x = [1.0, 1e308, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0];
        let got_ov = lfilter(&huge_b, &[1.0], &huge_x).expect("overflow");
        let exp_ov = reference_df2t(&huge_b, &[1.0], &huge_x, vec![0.0; 2]);
        assert_bits_eq(&got_ov, &exp_ov, "fir overflow guard");
    }
}
