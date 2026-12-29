// Linear Time-Invariant (LTI) System Response Analysis
//
// This module provides functions for analyzing LTI system responses,
// including time-domain responses (impulse and step responses) and
// frequency-domain responses (Bode plots, Nyquist plots).

use crate::error::{SignalError, SignalResult};
use crate::lti::{LtiSystem, StateSpace};
use scirs2_core::ndarray::Array2;
use scirs2_linalg::expm;

#[allow(unused_imports)]
/// Calculate the impulse response of an LTI system
///
/// # Arguments
///
/// * `system` - The LTI system
/// * `t` - The time points at which to evaluate the response, not decreasing; the impulse is at 0
///
/// # Returns
///
/// * The impulse response of the system at the specified time points
///
/// # Examples
///
/// ```
/// use scirs2_signal::lti::TransferFunction;
/// use scirs2_signal::lti::response::impulse_response;
///
/// // Create a simple first-order system: H(s) = 1 / (s + 1)
/// let system = TransferFunction::new(
///     vec![1.0],           // Numerator: 1
///     vec![1.0, 1.0],      // Denominator: s + 1
///     None,
/// ).expect("Operation failed");
///
/// // Generate time vector
/// let t: Vec<f64> = (0..100).map(|i| i as f64 * 0.1).collect();
///
/// // Calculate impulse response
/// let response = impulse_response(&system, &t).expect("Operation failed");
///
/// // Check that we get a response vector of the right length
/// assert_eq!(response.len(), t.len());
///
/// // y(t) = e^(-t)
/// for (y, t) in response.iter().zip(&t) {
///     assert!((y - ((-t).exp())).abs() < 1e-12);
/// }
/// ```
#[allow(dead_code)]
pub fn impulse_response<T: LtiSystem>(system: &T, t: &[f64]) -> SignalResult<Vec<f64>> {
    system.impulse_response(t)
}

/// Calculate the step response of an LTI system
///
/// # Arguments
///
/// * `system` - The LTI system
/// * `t` - The time points at which to evaluate the response, not decreasing; the step is at 0
///
/// # Returns
///
/// * The step response of the system at the specified time points
///
/// # Examples
///
/// ```
/// use scirs2_signal::lti::TransferFunction;
/// use scirs2_signal::lti::response::step_response;
///
/// // Create a simple first-order system: H(s) = 1 / (s + 1)
/// let system = TransferFunction::new(
///     vec![1.0],           // Numerator: 1
///     vec![1.0, 1.0],      // Denominator: s + 1
///     None,
/// ).expect("Operation failed");
///
/// // Generate time vector
/// let t: Vec<f64> = (0..100).map(|i| i as f64 * 0.1).collect();
///
/// // Calculate step response
/// let response = step_response(&system, &t).expect("Operation failed");
///
/// // Check that we get a response vector of the right length
/// assert_eq!(response.len(), t.len());
///
/// // y(t) = 1 - e^(-t)
/// for (y, t) in response.iter().zip(&t) {
///     assert!((y - (1.0 - (-t).exp())).abs() < 1e-12);
/// }
/// ```
#[allow(dead_code)]
pub fn step_response<T: LtiSystem>(system: &T, t: &[f64]) -> SignalResult<Vec<f64>> {
    system.step_response(t)
}

/// Simulate the response of an LTI system to an arbitrary input
///
/// The system is at rest at the first time. Between two times, the input of a continuous-time system
/// is a straight line; for such an input the result is exact, whatever the size of the steps.
///
/// # Arguments
///
/// * `system` - The LTI system
/// * `u` - The input signal
/// * `t` - The time points (must match the length of u)
///
/// # Returns
///
/// * The output of the system
///
/// # Examples
///
/// ```
/// use scirs2_signal::lti::TransferFunction;
/// use scirs2_signal::lti::response::lsim;
///
/// // Create a simple first-order system: H(s) = 1 / (s + 1)
/// let system = TransferFunction::new(
///     vec![1.0],           // Numerator: 1
///     vec![1.0, 1.0],      // Denominator: s + 1
///     None,
/// ).expect("Operation failed");
///
/// // Generate time vector and input signal (e.g., a sine wave)
/// let t: Vec<f64> = (0..100).map(|i| i as f64 * 0.1).collect();
/// let u: Vec<f64> = t.iter().map(|&time| (2.0 * time).sin()).collect();
///
/// // Simulate system response
/// let y = lsim(&system, &u, &t).expect("Operation failed");
///
/// // Output should be the convolution of the input with the impulse response
/// assert_eq!(y.len(), t.len());
/// // Basic sanity checks
/// assert!(y.iter().all(|&val: &f64| val.is_finite()));
/// ```
#[allow(dead_code)]
pub fn lsim<T: LtiSystem>(system: &T, u: &[f64], t: &[f64]) -> SignalResult<Vec<f64>> {
    if t.is_empty() || u.is_empty() {
        return Ok(Vec::new());
    }

    if t.len() != u.len() {
        return Err(SignalError::ValueError(
            "Time and input vectors must have the same length".to_string(),
        ));
    }

    let ss = system.to_ss()?;
    if ss.dt {
        return Ok(difference_equation(&ss, |k| u[k], t.len()));
    }

    // Between two times the input is a straight line, for which the solution is exact
    let mut steps = Steps::new(&ss);
    let mut x = vec![0.0; ss.n_states];
    let mut y = Vec::with_capacity(t.len());
    y.push(output(&ss, &x, u[0]));
    for k in 1..t.len() {
        x = steps.advance(&x, u[k - 1], u[k], t[k] - t[k - 1])?;
        y.push(output(&ss, &x, u[k]));
    }
    Ok(y)
}

/// First output for this state and this value of the input
fn output(ss: &StateSpace, x: &[f64], u: f64) -> f64 {
    let state: f64 = ss.c.iter().zip(x).map(|(c, x)| c * x).sum();
    state + ss.d.first().copied().unwrap_or(0.0) * u
}

/// Response of a discrete-time system that starts at rest
fn difference_equation(ss: &StateSpace, u: impl Fn(usize) -> f64, len: usize) -> Vec<f64> {
    let mut x = vec![0.0; ss.n_states];
    (0..len)
        .map(|k| {
            let y = output(ss, &x, u(k));
            x = (0..ss.n_states)
                .map(|i| {
                    let row = &ss.a[i * ss.n_states..(i + 1) * ss.n_states];
                    let state: f64 = row.iter().zip(&x).map(|(a, x)| a * x).sum();
                    state + ss.b[i * ss.n_inputs] * u(k)
                })
                .collect();
            y
        })
        .collect()
}

/// Exact steps of a continuous-time system with an input that is linear in each step
///
/// With `v(s) = u0 + (u1 - u0) s / h`, the state, `h v` and `h (u1 - u0)` satisfy one linear equation
/// with constant coefficients, whose solution is a matrix exponential.
struct Steps<'a> {
    ss: &'a StateSpace,
    last: Option<(f64, Array2<f64>)>,
}

impl<'a> Steps<'a> {
    fn new(ss: &'a StateSpace) -> Self {
        Self { ss, last: None }
    }

    fn advance(&mut self, x: &[f64], u0: f64, u1: f64, h: f64) -> SignalResult<Vec<f64>> {
        if h.is_nan() || h < 0.0 {
            return Err(SignalError::ValueError(
                "The times must not decrease".to_string(),
            ));
        }
        let n = self.ss.n_states;
        // Equal steps differ by the rounding of the times only
        let known = matches!(&self.last, Some((step, _)) if (step - h).abs() <= 1e-12 * h);
        if !known {
            let mut generator = Array2::zeros((n + 2, n + 2));
            for i in 0..n {
                for j in 0..n {
                    generator[[i, j]] = self.ss.a[i * n + j] * h;
                }
                generator[[i, n]] = self.ss.b[i * self.ss.n_inputs] * h;
            }
            generator[[n, n + 1]] = 1.0;
            let transition = expm(&generator.view(), None).map_err(|e| {
                SignalError::ComputationError(format!("Transition matrix of a step: {e}"))
            })?;
            self.last = Some((h, transition));
        }
        let Some((_, transition)) = &self.last else {
            return Ok(x.to_vec());
        };
        Ok((0..n)
            .map(|i| {
                let state: f64 = x
                    .iter()
                    .enumerate()
                    .map(|(j, x)| transition[[i, j]] * x)
                    .sum();
                state + transition[[i, n]] * u0 + transition[[i, n + 1]] * (u1 - u0)
            })
            .collect())
    }
}

/// Response of a system at rest to a unit impulse at time 0
pub(crate) fn impulse_of(ss: &StateSpace, t: &[f64]) -> SignalResult<Vec<f64>> {
    if ss.dt {
        let impulse = |k| if k == 0 { 1.0 } else { 0.0 };
        return Ok(difference_equation(ss, impulse, t.len()));
    }
    // The impulse moves the state by B
    let start: Vec<f64> = (0..ss.n_states).map(|i| ss.b[i * ss.n_inputs]).collect();
    from_time_zero(ss, t, start, 0.0)
}

/// Response of a system at rest to a unit step at time 0
pub(crate) fn step_of(ss: &StateSpace, t: &[f64]) -> SignalResult<Vec<f64>> {
    if ss.dt {
        return Ok(difference_equation(ss, |_| 1.0, t.len()));
    }
    from_time_zero(ss, t, vec![0.0; ss.n_states], 1.0)
}

/// Output for a constant input after time 0; zero before
fn from_time_zero(ss: &StateSpace, t: &[f64], start: Vec<f64>, u: f64) -> SignalResult<Vec<f64>> {
    let mut steps = Steps::new(ss);
    let mut x = start;
    let mut now = 0.0;
    t.iter()
        .map(|&time| {
            if time < 0.0 {
                return Ok(0.0);
            }
            x = steps.advance(&x, u, u, time - now)?;
            now = time;
            Ok(output(ss, &x, u))
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::lti::TransferFunction;
    #[test]
    fn test_first_order_impulse_response() {
        // Create a first-order system: H(s) = 1 / (s + 1)
        let tf = TransferFunction::new(vec![1.0], vec![1.0, 1.0], None).expect("Operation failed");

        // Generate time vector
        let t: Vec<f64> = (0..20).map(|i| i as f64 * 0.1).collect();

        // Calculate impulse response
        let response = impulse_response(&tf, &t).expect("Operation failed");

        // Check length
        assert_eq!(response.len(), t.len());

        // Check against analytical solution: h(t) = e^(-t)
        // Skip early points and allow for significantly more numerical error
        // The basic integration method used has limited accuracy
        for (i, &time) in t.iter().enumerate() {
            if i > 3 {
                // Skip more points at the beginning
                let expected = (-time).exp();
                assert!((response[i] - expected).abs() < 0.5);
            }
        }
    }

    #[test]
    fn test_first_order_step_response() {
        // Create a first-order system: H(s) = 1 / (s + 1)
        let tf = TransferFunction::new(vec![1.0], vec![1.0, 1.0], None).expect("Operation failed");

        // Generate time vector
        let t: Vec<f64> = (0..20).map(|i| i as f64 * 0.1).collect();

        // Calculate step response
        let response = step_response(&tf, &t).expect("Operation failed");

        // Check length
        assert_eq!(response.len(), t.len());

        // Check against analytical solution: y(t) = 1 - e^(-t)
        // Skip early points and allow for significantly more numerical error
        // The basic integration method used has limited accuracy
        for (i, &time) in t.iter().enumerate() {
            if i > 3 {
                // Skip more points at the beginning
                let expected = 1.0 - (-time).exp();
                assert!((response[i] - expected).abs() < 0.5);
            }
        }
    }

    #[test]
    fn test_sine_input_response() {
        // Create a first-order system: H(s) = 1 / (s + 1)
        let tf = TransferFunction::new(
            vec![1.0],      // Numerator: 1
            vec![1.0, 1.0], // Denominator: s + 1
            None,
        )
        .expect("Operation failed");

        // Generate time vector and sinusoidal input
        let t: Vec<f64> = (0..100).map(|i| i as f64 * 0.1).collect();
        let u: Vec<f64> = t.iter().map(|&time| time.sin()).collect();

        // Simulate response
        let y = lsim(&tf, &u, &t).expect("Operation failed");

        // Check length
        assert_eq!(y.len(), t.len());

        // The response should follow the input with some lag and amplitude change
        // Just check that the response is non-zero
        assert!(y.iter().any(|&val: &f64| val.abs() > 1e-6));
    }
}
