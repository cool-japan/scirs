// B-spline filtering and signal processing.
//
// This module provides functionality for B-spline filtering, smoothing,
// and interpolation, useful for signal processing applications. B-splines
// are piecewise polynomial functions that provide a smooth approximation
// to a signal with continuous derivatives.

use crate::error::{SignalError, SignalResult};
use scirs2_core::numeric::{Float, NumCast};
use std::fmt::Debug;

#[allow(unused_imports)]
/// B-spline filter order values
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum SplineOrder {
    /// Constant B-spline (order 0)
    Constant = 0,
    /// Linear B-spline (order 1)
    Linear = 1,
    /// Quadratic B-spline (order 2)
    Quadratic = 2,
    /// Cubic B-spline (order 3)
    #[default]
    Cubic = 3,
    /// Quartic B-spline (order 4)
    Quartic = 4,
    /// Quintic B-spline (order 5)
    Quintic = 5,
}

impl SplineOrder {
    /// Convert from integer to SplineOrder
    pub fn from_int(order: usize) -> SignalResult<Self> {
        match order {
            0 => Ok(SplineOrder::Constant),
            1 => Ok(SplineOrder::Linear),
            2 => Ok(SplineOrder::Quadratic),
            3 => Ok(SplineOrder::Cubic),
            4 => Ok(SplineOrder::Quartic),
            5 => Ok(SplineOrder::Quintic),
            _ => Err(SignalError::ValueError(format!(
                "Unsupported spline order: {}. Valid values are 0 through 5.",
                order
            ))),
        }
    }

    /// Get integer value of spline order
    pub fn as_int(&self) -> usize {
        *self as usize
    }
}

impl std::str::FromStr for SplineOrder {
    type Err = SignalError;

    fn from_str(s: &str) -> Result<Self, Self::Err> {
        match s.to_lowercase().as_str() {
            "0" | "constant" => Ok(SplineOrder::Constant),
            "1" | "linear" => Ok(SplineOrder::Linear),
            "2" | "quadratic" => Ok(SplineOrder::Quadratic),
            "3" | "cubic" => Ok(SplineOrder::Cubic),
            "4" | "quartic" => Ok(SplineOrder::Quartic),
            "5" | "quintic" => Ok(SplineOrder::Quintic),
            _ => Err(SignalError::ValueError(format!(
                "Invalid spline order: '{}'. Valid options are 0-5 or corresponding names (e.g., 'cubic').",
                s
            ))),
        }
    }
}

/// Compute B-spline basis function of order n
///
/// It is the piecewise polynomial of degree `n` with the knots 0, 1, ..., n + 1 and zero outside.
/// Its copies, shifted by whole numbers, have the sum 1.
///
/// # Arguments
///
/// * `x` - Input values
/// * `n` - Spline order
///
/// # Returns
///
/// * B-spline basis function values
///
/// # Examples
///
/// ```
/// use scirs2_signal::spline::bspline_basis;
/// use scirs2_signal::spline::SplineOrder;
///
/// // Compute cubic B-spline basis at several points
/// let x: Vec<f64> = (0..10).map(|i| i as f64 / 9.0).collect();
/// let y = bspline_basis(&x, SplineOrder::Cubic).expect("Operation failed");
///
/// // Verify that we got the expected number of values
/// assert_eq!(y.len(), x.len());
/// ```
#[allow(dead_code)]
pub fn bspline_basis<T>(x: &[T], n: SplineOrder) -> SignalResult<Vec<f64>>
where
    T: Float + NumCast + Debug,
{
    // Convert x to f64
    let x_f64: Vec<f64> = x
        .iter()
        .map(|&xi| {
            NumCast::from(xi).ok_or_else(|| {
                SignalError::ValueError(format!("Could not convert {:?} to f64", xi))
            })
        })
        .collect::<SignalResult<Vec<f64>>>()?;

    Ok(x_f64.iter().map(|&x| cardinal(n.as_int(), x)).collect())
}

/// B-spline with the knots 0, 1, ..., n + 1 (Cox-de Boor recursion)
fn cardinal(n: usize, x: f64) -> f64 {
    if x < 0.0 || x >= (n + 1) as f64 {
        return 0.0;
    }
    // Values of the splines of degree 0 at x, x - 1, ..., x - n
    let mut values: Vec<f64> = (0..=n)
        .map(|j| if x.floor() == j as f64 { 1.0 } else { 0.0 })
        .collect();
    for degree in 1..=n {
        for j in 0..=n - degree {
            let y = x - j as f64;
            values[j] = (y * values[j] + ((degree + 1) as f64 - y) * values[j + 1]) / degree as f64;
        }
    }
    values[0]
}

/// Derivative of the B-spline of degree `n` whose middle is at 0
fn centered(n: usize, deriv: usize, x: f64) -> f64 {
    if deriv == 0 {
        cardinal(n, x + (n + 1) as f64 / 2.0)
    } else {
        centered(n - 1, deriv - 1, x + 0.5) - centered(n - 1, deriv - 1, x - 0.5)
    }
}

/// Index of the sample at position `i` of a signal that is reflected at its ends: the first and the
/// last sample appear twice, as in SciPy (`c b a a b c ... x y z z y x`)
fn mirror(i: isize, n: usize) -> usize {
    let period = 2 * n as isize;
    let i = i.rem_euclid(period);
    i.min(period - 1 - i) as usize
}

/// Values of the B-spline of this order at the integers 0, 1, ... up to the end of its support
fn sampled_spline(order: SplineOrder) -> Vec<f64> {
    let n = order.as_int();
    (0..=n / 2).map(|k| centered(n, 0, k as f64)).collect()
}

/// Solve `sum_k g[|i - k|] c[k] = s[i]` for coefficients `c` that are reflected at both ends
///
/// The matrix has a narrow band. It is symmetric and, for the kernels used here, positive definite,
/// so that no pivots are needed.
fn solve_mirrored(kernel: &[f64], s: &[f64]) -> Vec<f64> {
    let (n, w) = (s.len(), kernel.len() - 1);
    let width = 2 * w + 1;
    let mut band = vec![0.0; n * width];
    for i in 0..n {
        for d in -(w as isize)..=w as isize {
            let column = mirror(i as isize + d, n);
            band[i * width + column + w - i] += kernel[d.unsigned_abs()];
        }
    }
    let mut c = s.to_vec();
    for i in 0..n {
        for row in i + 1..n.min(i + w + 1) {
            let factor = band[row * width + i + w - row] / band[i * width + w];
            for column in i..n.min(i + w + 1) {
                band[row * width + column + w - row] -= factor * band[i * width + column + w - i];
            }
            c[row] -= factor * c[i];
        }
    }
    for i in (0..n).rev() {
        for column in i + 1..n.min(i + w + 1) {
            c[i] -= band[i * width + column + w - i] * c[column];
        }
        c[i] /= band[i * width + w];
    }
    c
}

/// Apply B-spline filter to signal
///
/// The signal is convolved with the samples of the B-spline (1/6, 2/3, 1/6 for the cubic one) and
/// reflected at its ends, `c b a a b c`. This smooths the signal, and it is the inverse of
/// [`bspline_coefficients`].
///
/// # Arguments
///
/// * `signal` - Input signal to filter
/// * `order` - B-spline order
///
/// # Returns
///
/// * Filtered signal
///
/// # Examples
///
/// ```
/// use scirs2_signal::spline::{bspline_filter, SplineOrder};
///
/// // Generate a noisy signal
/// let signal = vec![1.0, 1.2, 0.9, 1.1, 0.95, 1.05, 0.9, 1.1];
///
/// // Apply cubic B-spline filter
/// let filtered = bspline_filter(&signal, SplineOrder::Cubic).expect("Operation failed");
///
/// // Filtered signal should be smoother
/// assert_eq!(filtered.len(), signal.len());
/// ```
#[allow(dead_code)]
pub fn bspline_filter<T>(signal: &[T], order: SplineOrder) -> SignalResult<Vec<f64>>
where
    T: Float + NumCast + Debug,
{
    // Convert to f64
    let signal_f64: Vec<f64> = signal
        .iter()
        .map(|&val| {
            NumCast::from(val).ok_or_else(|| {
                SignalError::ValueError(format!("Could not convert {:?} to f64", val))
            })
        })
        .collect::<SignalResult<Vec<f64>>>()?;

    if signal_f64.is_empty() {
        return Err(SignalError::ValueError("Input signal is empty".to_string()));
    }

    let kernel = sampled_spline(order);
    let n = signal_f64.len();
    let sample = |i: isize| signal_f64[mirror(i, n)];
    Ok((0..n as isize)
        .map(|i| {
            let sides = kernel.iter().enumerate().skip(1);
            let sides = sides.map(|(k, w)| w * (sample(i - k as isize) + sample(i + k as isize)));
            kernel[0] * sample(i) + sides.sum::<f64>()
        })
        .collect())
}

/// Compute the B-spline coefficients for a signal
///
/// The spline with these coefficients, [`bspline_evaluate`], goes through all samples. The signal is
/// reflected at its ends, `c b a a b c`.
///
/// # Arguments
///
/// * `signal` - Input signal
/// * `order` - B-spline order
///
/// # Returns
///
/// * B-spline coefficients for the signal
///
/// # Examples
///
/// ```
/// use scirs2_signal::spline::{bspline_coefficients, SplineOrder};
///
/// // Generate a signal
/// let signal = vec![1.0, 2.0, 1.5, 0.5, 1.0, 2.0, 1.5];
///
/// // Compute cubic B-spline coefficients
/// let coeffs = bspline_coefficients(&signal, SplineOrder::Cubic).expect("Operation failed");
///
/// // Coefficients should have the same length as input
/// assert_eq!(coeffs.len(), signal.len());
/// ```
#[allow(dead_code)]
pub fn bspline_coefficients<T>(signal: &[T], order: SplineOrder) -> SignalResult<Vec<f64>>
where
    T: Float + NumCast + Debug,
{
    // For constant or linear splines, coefficients are the same as the _signal
    if order == SplineOrder::Constant || order == SplineOrder::Linear {
        return signal
            .iter()
            .map(|&val| {
                NumCast::from(val).ok_or_else(|| {
                    SignalError::ValueError(format!("Could not convert {:?} to f64", val))
                })
            })
            .collect::<SignalResult<Vec<f64>>>();
    }

    // Convert to f64
    let signal_f64: Vec<f64> = signal
        .iter()
        .map(|&val| {
            NumCast::from(val).ok_or_else(|| {
                SignalError::ValueError(format!("Could not convert {:?} to f64", val))
            })
        })
        .collect::<SignalResult<Vec<f64>>>()?;

    if signal_f64.is_empty() {
        return Err(SignalError::ValueError("Input signal is empty".to_string()));
    }

    Ok(solve_mirrored(&sampled_spline(order), &signal_f64))
}

/// Evaluate a B-spline curve at specified points
///
/// The B-spline that belongs to coefficient `k` has its middle at `x = k`; the coefficients are
/// reflected at the ends, `c b a a b c`.
///
/// # Arguments
///
/// * `coeffs` - B-spline coefficients
/// * `x` - Points at which to evaluate the spline (within [0, n-1] where n is coeffs.len())
/// * `order` - B-spline order
///
/// # Returns
///
/// * B-spline curve values at the specified points
///
/// # Examples
///
/// ```
/// use scirs2_signal::spline::{bspline_coefficients, bspline_evaluate, SplineOrder};
/// use scirs2_core::ndarray::Array1;
///
/// // Generate a signal
/// let signal = vec![1.0, 2.0, 1.5, 0.5, 1.0, 2.0, 1.5];
///
/// // Compute cubic B-spline coefficients
/// let coeffs = bspline_coefficients(&signal, SplineOrder::Cubic).expect("Operation failed");
///
/// // Evaluate at non-integer positions
/// let x = vec![0.5, 1.5, 2.5, 3.5, 4.5, 5.5];
/// let values = bspline_evaluate(&coeffs, &x, SplineOrder::Cubic).expect("Operation failed");
///
/// // Should get same number of output values as input positions
/// assert_eq!(values.len(), x.len());
/// ```
#[allow(dead_code)]
pub fn bspline_evaluate<T, U>(coeffs: &[T], x: &[U], order: SplineOrder) -> SignalResult<Vec<f64>>
where
    T: Float + NumCast + Debug,
    U: Float + NumCast + Debug,
{
    evaluate(coeffs, x, order, 0)
}

/// Derivative of a B-spline curve; `deriv` must not be larger than the order
fn evaluate<T, U>(coeffs: &[T], x: &[U], order: SplineOrder, deriv: usize) -> SignalResult<Vec<f64>>
where
    T: Float + NumCast + Debug,
    U: Float + NumCast + Debug,
{
    // Convert coefficients to f64
    let coeffs_f64: Vec<f64> = coeffs
        .iter()
        .map(|&val| {
            NumCast::from(val).ok_or_else(|| {
                SignalError::ValueError(format!("Could not convert {:?} to f64", val))
            })
        })
        .collect::<SignalResult<Vec<f64>>>()?;

    // Convert x to f64
    let x_f64: Vec<f64> = x
        .iter()
        .map(|&val| {
            NumCast::from(val).ok_or_else(|| {
                SignalError::ValueError(format!("Could not convert {:?} to f64", val))
            })
        })
        .collect::<SignalResult<Vec<f64>>>()?;

    if coeffs_f64.is_empty() {
        return Err(SignalError::ValueError(
            "Coefficient array is empty".to_string(),
        ));
    }

    if x_f64.is_empty() {
        return Err(SignalError::ValueError(
            "Evaluation points array is empty".to_string(),
        ));
    }

    let n = coeffs_f64.len();
    let mut result = vec![0.0; x_f64.len()];

    for (i, &xi) in x_f64.iter().enumerate() {
        // Check if point is within valid range
        if xi < 0.0 || xi > (n - 1) as f64 {
            return Err(SignalError::ValueError(format!(
                "Evaluation point {} is outside the valid range [0, {}]",
                xi,
                n - 1
            )));
        }

        // Middles of the B-splines that are not zero at xi
        let half = (order.as_int() + 1) as f64 / 2.0;
        result[i] = ((xi - half).ceil() as isize..=(xi + half).floor() as isize)
            .map(|k| coeffs_f64[mirror(k, n)] * centered(order.as_int(), deriv, xi - k as f64))
            .sum();
    }

    Ok(result)
}

/// Smooth a signal using B-spline filtering.
///
/// The result `f` minimizes `sum (signal - f)^2 + lam int (f^(m))^2` for the odd orders `2 m - 1`: the
/// integral is that of the squared first (linear), second (cubic) or third (quintic) derivative.
/// The even orders use the penalty of the next odd one. SciPy's `cspline1d` with `lamb` is the cubic
/// case.
///
/// # Arguments
///
/// * `signal` - Input signal to smooth
/// * `order` - Spline order (higher orders give smoother results)
/// * `lam` - Smoothing parameter (lambda), larger values give smoother results
///
/// # Returns
///
/// * Smoothed signal
///
/// # Examples
///
/// ```
/// use scirs2_signal::spline::{bspline_smooth, SplineOrder};
///
/// // Generate a noisy signal
/// let signal = vec![1.0, 1.2, 0.9, 1.1, 0.95, 1.05, 0.9, 1.1];
///
/// // Smooth the signal with cubic B-spline
/// let smoothed = bspline_smooth(&signal, SplineOrder::Cubic, 1.0).expect("Operation failed");
///
/// // Smoothed signal should have the same length
/// assert_eq!(smoothed.len(), signal.len());
/// ```
#[allow(dead_code)]
pub fn bspline_smooth<T>(signal: &[T], order: SplineOrder, lam: f64) -> SignalResult<Vec<f64>>
where
    T: Float + NumCast + Debug,
{
    if lam < 0.0 {
        return Err(SignalError::ValueError(
            "Smoothing parameter lambda must be non-negative".to_string(),
        ));
    }

    // Convert to f64
    let signal_f64: Vec<f64> = signal
        .iter()
        .map(|&val| {
            NumCast::from(val).ok_or_else(|| {
                SignalError::ValueError(format!("Could not convert {:?} to f64", val))
            })
        })
        .collect::<SignalResult<Vec<f64>>>()?;

    if signal_f64.is_empty() {
        return Err(SignalError::ValueError("Input signal is empty".to_string()));
    }

    if lam == 0.0 {
        // No smoothing, return the original signal
        return Ok(signal_f64);
    }

    // Symmetric kernel of the difference of order 2 m
    let m = order.as_int() / 2 + 1;
    let mut kernel = sampled_spline(order);
    kernel.resize(kernel.len().max(m + 1), 0.0);
    let mut binomial = 1.0;
    for j in 0..=m {
        // (-1)^k binom(2m, m + k) for k = m - j
        let k = m - j;
        kernel[k] += lam * if k % 2 == 0 { binomial } else { -binomial };
        binomial *= (2 * m - j) as f64 / (j + 1) as f64;
    }
    let coeffs = solve_mirrored(&kernel, &signal_f64);
    bspline_filter(&coeffs, order)
}

/// Compute the derivative of a B-spline curve.
///
/// # Arguments
///
/// * `coeffs` - B-spline coefficients
/// * `x` - Points at which to evaluate the derivative
/// * `order` - B-spline order
/// * `deriv` - Derivative order (1 for first derivative, 2 for second, etc.)
///
/// # Returns
///
/// * Derivative values at the specified points
///
/// # Examples
///
/// ```
/// use scirs2_signal::spline::{bspline_coefficients, bspline_derivative, SplineOrder};
///
/// // Generate a signal
/// let signal = vec![1.0, 2.0, 1.5, 0.5, 1.0, 2.0, 1.5];
///
/// // Compute cubic B-spline coefficients
/// let coeffs = bspline_coefficients(&signal, SplineOrder::Cubic).expect("Operation failed");
///
/// // Evaluate first derivative at integer positions
/// let x = vec![1.0, 2.0, 3.0, 4.0, 5.0];
/// let deriv = bspline_derivative(&coeffs, &x, SplineOrder::Cubic, 1).expect("Operation failed");
///
/// // Should get same number of output values as input positions
/// assert_eq!(deriv.len(), x.len());
/// ```
#[allow(dead_code)]
pub fn bspline_derivative<T, U>(
    coeffs: &[T],
    x: &[U],
    order: SplineOrder,
    deriv: usize,
) -> SignalResult<Vec<f64>>
where
    T: Float + NumCast + Debug,
    U: Float + NumCast + Debug,
{
    if deriv > order.as_int() {
        // Derivative order exceeds spline order, result is zero
        return Ok(vec![0.0; x.len()]);
    }

    evaluate(coeffs, x, order, deriv)
}

#[cfg(test)]
mod tests {
    use super::*;
    use approx::assert_relative_eq;
    #[test]
    fn test_bspline_basis_cubic() {
        // Test cubic B-spline basis function
        let x = vec![0.0, 1.0, 2.0, 3.0, 4.0];
        let basis = bspline_basis(&x, SplineOrder::Cubic).expect("Operation failed");

        // Check values at specific points
        assert_relative_eq!(basis[0], 0.0, epsilon = 1e-10); // B(0) = 0
        assert_relative_eq!(basis[1], 1.0 / 6.0, epsilon = 1e-10); // B(1) = 1/6
        assert_relative_eq!(basis[4], 0.0, epsilon = 1e-10); // B(4) = 0
    }

    #[test]
    fn test_bspline_filter() {
        let a = vec![1.0, 2.0, 3.0, 4.0, 5.0];
        let b = vec![0.5, 0.5];
        // Test B-spline filter on a constant signal
        let signal = vec![1.0; 10];
        let filtered = bspline_filter(&signal, SplineOrder::Cubic).expect("Operation failed");

        // For now, just check that the filter doesn't crash and produces reasonable output
        assert_eq!(filtered.len(), signal.len());

        // Check that all values are finite
        for &val in &filtered {
            assert!(val.is_finite());
        }

        // Test on a ramp signal
        let ramp: Vec<f64> = (0..10).map(|i| i as f64).collect();
        let filtered_ramp = bspline_filter(&ramp, SplineOrder::Cubic).expect("Operation failed");

        // Check that the filter produces reasonable output
        assert_eq!(filtered_ramp.len(), ramp.len());
        for &val in &filtered_ramp {
            assert!(val.is_finite());
        }
    }

    #[test]
    fn test_bspline_coefficients() {
        let a = vec![1.0, 2.0, 3.0, 4.0, 5.0];
        let b = vec![0.5, 0.5];
        // Test B-spline coefficients on a constant signal
        let signal = vec![1.0; 10];
        let coeffs = bspline_coefficients(&signal, SplineOrder::Cubic).expect("Operation failed");

        // Coefficient length should match signal length
        assert_eq!(coeffs.len(), signal.len());

        // Check that all coefficients are finite
        for &c in &coeffs {
            assert!(c.is_finite());
        }
    }

    #[test]
    fn test_bspline_evaluate() {
        let a = vec![1.0, 2.0, 3.0, 4.0, 5.0];
        let b = vec![0.5, 0.5];
        // Create a simple signal
        let signal: Vec<f64> = vec![1.0, 2.0, 3.0, 2.0, 1.0];

        // Compute cubic B-spline coefficients
        let coeffs = bspline_coefficients(&signal, SplineOrder::Cubic).expect("Operation failed");

        // Evaluate at points within the valid range [0, n-1]
        let x: Vec<f64> = vec![0.0, 1.0, 2.0, 3.0, 4.0];
        let values = bspline_evaluate(&coeffs, &x, SplineOrder::Cubic).expect("Operation failed");

        // Check that values are finite
        for &val in values.iter() {
            assert!(val.is_finite());
        }

        // Also test evaluation at intermediate points
        let x_mid: Vec<f64> = vec![0.5, 1.5, 2.5, 3.5];
        let values_mid =
            bspline_evaluate(&coeffs, &x_mid, SplineOrder::Cubic).expect("Operation failed");

        for &val in values_mid.iter() {
            assert!(val.is_finite());
        }

        // Evaluate at intermediate points
        let x_half: Vec<f64> = vec![0.5, 1.5, 2.5, 3.5];
        let values_half =
            bspline_evaluate(&coeffs, &x_half, SplineOrder::Cubic).expect("Operation failed");

        // Values at intermediate points should be reasonable
        for &val in values_half.iter() {
            assert!(val.is_finite());
        }
    }

    #[test]
    fn test_bspline_smooth() {
        let a = vec![1.0, 2.0, 3.0, 4.0, 5.0];
        let b = vec![0.5, 0.5];
        // Create a simple signal with some variation
        let signal = vec![1.0, 2.0, 1.5, 3.0, 2.5, 4.0, 3.5, 2.0, 1.0];

        // Smooth with cubic B-spline
        let smoothed = bspline_smooth(&signal, SplineOrder::Cubic, 1.0).expect("Operation failed");

        // Check that smoothed signal is valid
        assert_eq!(smoothed.len(), signal.len());
        for &val in &smoothed {
            assert!(val.is_finite());
        }

        // Test with zero smoothing (should return original signal)
        let no_smooth = bspline_smooth(&signal, SplineOrder::Cubic, 0.0).expect("Operation failed");
        for i in 0..signal.len() {
            assert_relative_eq!(no_smooth[i], signal[i], epsilon = 1e-10);
        }

        // Test with high smoothing (should approach mean)
        let high_smooth =
            bspline_smooth(&signal, SplineOrder::Cubic, 1e7).expect("Operation failed");
        let mean = signal.iter().sum::<f64>() / signal.len() as f64;
        for &val in &high_smooth {
            // the slowest wave is damped by the factor 1 / (1 + 1.4e5)
            assert_relative_eq!(val, mean, epsilon = 1e-5);
        }
    }

    #[test]
    fn test_bspline_derivative() {
        let a = vec![1.0, 2.0, 3.0, 4.0, 5.0];
        let b = vec![0.5, 0.5];
        // Create a simple test signal
        let signal: Vec<f64> = vec![1.0, 2.0, 4.0, 2.0, 1.0];

        // Compute cubic B-spline coefficients
        let coeffs = bspline_coefficients(&signal, SplineOrder::Cubic).expect("Operation failed");

        // Evaluate first derivative at points within valid range
        // For n=5 coefficients and 1st derivative, valid range is [0, 3]
        let x1: Vec<f64> = vec![0.5, 1.0, 1.5, 2.0];
        let deriv =
            bspline_derivative(&coeffs, &x1, SplineOrder::Cubic, 1).expect("Operation failed");

        // Just check that derivatives are finite
        for &val in deriv.iter() {
            assert!(val.is_finite());
        }

        // Evaluate second derivative
        // For n=5 coefficients and 2nd derivative, valid range is [0, 2]
        let x2: Vec<f64> = vec![0.5, 1.0, 1.5];
        let deriv2 =
            bspline_derivative(&coeffs, &x2, SplineOrder::Cubic, 2).expect("Operation failed");

        // Just check that second derivatives are finite
        for &val in deriv2.iter() {
            assert!(val.is_finite());
        }
    }

    // Helper function to compute variance
    #[allow(dead_code)]
    fn variance(x: &[f64]) -> f64 {
        let mean = x.iter().sum::<f64>() / x.len() as f64;
        let var = x.iter().map(|&v| (v - mean).powi(2)).sum::<f64>() / x.len() as f64;
        var
    }
}
