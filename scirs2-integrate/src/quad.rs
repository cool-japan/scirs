//! Numerical quadrature methods for integration
//!
//! This module provides implementations of various numerical quadrature methods
//! for approximating the definite integral of a function.

use crate::error::{IntegrateError, IntegrateResult};
use crate::quad_vec::{
    gauss_kronrod, GK21_GAUSS, GK21_KRONROD, GK21_NODES, INITIAL_PIECES, ROUNDING,
};
use crate::IntegrateFloat;
use std::f64::consts::PI;
use std::fmt::Debug;

/// Options for controlling the behavior of the adaptive quadrature algorithm
#[derive(Debug, Clone)]
pub struct QuadOptions<F: IntegrateFloat> {
    /// Absolute error tolerance
    pub abs_tol: F,
    /// Relative error tolerance
    pub rel_tol: F,
    /// Maximum number of function evaluations
    pub max_evals: usize,
    /// Use absolute error as the convergence criterion
    pub use_abs_error: bool,
    /// Use Simpson's rule with 1000 intervals instead of the default adaptive algorithm
    pub use_simpson: bool,
}

impl<F: IntegrateFloat> Default for QuadOptions<F> {
    fn default() -> Self {
        Self {
            abs_tol: F::from_f64(1.49e-8).expect("Operation failed"), // Default from SciPy
            rel_tol: F::from_f64(1.49e-8).expect("Operation failed"), // Default from SciPy
            max_evals: 10_000,
            use_abs_error: false,
            use_simpson: false,
        }
    }
}

/// Result of a quadrature computation
#[derive(Debug, Clone)]
pub struct QuadResult<F: IntegrateFloat> {
    /// Estimated value of the integral
    pub value: F,
    /// Estimated absolute error
    pub abs_error: F,
    /// Number of function evaluations
    pub n_evals: usize,
    /// Flag indicating successful convergence
    pub converged: bool,
}

/// Compute the definite integral of a function using the composite trapezoid rule
///
/// # Arguments
///
/// * `f` - The function to integrate
/// * `a` - Lower bound of integration
/// * `b` - Upper bound of integration
/// * `n` - Number of intervals to use (default: 100)
///
/// # Returns
///
/// * The approximate value of the integral
///
/// # Examples
///
/// ```
/// use scirs2_integrate::trapezoid;
///
/// // Integrate f(x) = x² from 0 to 1 (exact result: 1/3)
/// let result = trapezoid(|x: f64| x * x, 0.0, 1.0, 100);
/// assert!((result - 1.0/3.0).abs() < 1e-4);
/// ```
#[allow(dead_code)]
pub fn trapezoid<F, Func>(f: Func, a: F, b: F, n: usize) -> F
where
    F: IntegrateFloat,
    Func: Fn(F) -> F,
{
    if n == 0 {
        return F::zero();
    }

    let h = (b - a) / F::from_usize(n).expect("Operation failed");
    let mut sum = F::from_f64(0.5).expect("Operation failed") * (f(a) + f(b));

    for i in 1..n {
        let x = a + F::from_usize(i).expect("Operation failed") * h;
        sum += f(x);
    }

    sum * h
}

/// Compute the definite integral of a function using the composite Simpson's rule
///
/// # Arguments
///
/// * `f` - The function to integrate
/// * `a` - Lower bound of integration
/// * `b` - Upper bound of integration
/// * `n` - Number of intervals to use (must be even, default: 100)
///
/// # Returns
///
/// * `Result<F, IntegrateError>` - The approximate value of the integral or an error
///
/// # Examples
///
/// ```
/// use scirs2_integrate::simpson;
///
/// // Integrate f(x) = x² from 0 to 1 (exact result: 1/3)
/// let result = simpson(|x: f64| x * x, 0.0, 1.0, 100).expect("Operation failed");
/// assert!((result - 1.0/3.0).abs() < 1e-6);
/// ```
#[allow(dead_code)]
pub fn simpson<F, Func>(mut f: Func, a: F, b: F, n: usize) -> IntegrateResult<F>
where
    F: IntegrateFloat,
    Func: FnMut(F) -> F,
{
    if n == 0 {
        return Ok(F::zero());
    }

    if !n.is_multiple_of(2) {
        return Err(IntegrateError::ValueError(
            "Number of intervals must be even".to_string(),
        ));
    }

    let h = (b - a) / F::from_usize(n).expect("Operation failed");
    let mut sum_even = F::zero();
    let mut sum_odd = F::zero();

    for i in 1..n {
        let x = a + F::from_usize(i).expect("Operation failed") * h;
        if i % 2 == 0 {
            sum_even += f(x);
        } else {
            sum_odd += f(x);
        }
    }

    let result = (f(a)
        + f(b)
        + F::from_f64(2.0).expect("Operation failed") * sum_even
        + F::from_f64(4.0).expect("Operation failed") * sum_odd)
        * h
        / F::from_f64(3.0).expect("Operation failed");
    Ok(result)
}

/// Compute the definite integral of a function using adaptive quadrature
///
/// The interval is split where the error of the 21-point Gauss-Kronrod rule is largest. Needing
/// more than `max_evals` evaluations or a value that is not finite is an error. `converged` is
/// false if rounding prevents the accuracy that was asked for.
///
/// A peak much narrower than a hundredth of the interval can escape every rule that evaluates the
/// integrand at chosen points. Split the interval at its position then.
///
/// # Arguments
///
/// * `f` - The function to integrate
/// * `a` - Lower bound of integration
/// * `b` - Upper bound of integration
/// * `options` - Optional integration parameters
///
/// # Returns
///
/// * `IntegrateResult<QuadResult<F>>` - The result of the integration or an error
///
/// # Examples
///
/// ```
/// use scirs2_integrate::quad;
///
/// // Integrate f(x) = x² from 0 to 1 (exact result: 1/3)
/// let result = quad(|x: f64| x * x, 0.0, 1.0, None).expect("Operation failed");
/// assert!((result.value - 1.0/3.0).abs() < 1e-8);
/// assert!(result.converged);
/// ```
#[allow(dead_code)]
pub fn quad<F, Func>(
    f: Func,
    a: F,
    b: F,
    options: Option<QuadOptions<F>>,
) -> IntegrateResult<QuadResult<F>>
where
    F: IntegrateFloat,
    Func: Fn(F) -> F + Copy,
{
    let opts = options.unwrap_or_default();
    if !a.is_finite() || !b.is_finite() {
        return Err(IntegrateError::ValueError(
            "Integration limits must be finite".to_string(),
        ));
    }
    let tolerance = |value: F| {
        if opts.use_abs_error {
            opts.abs_tol
        } else {
            opts.abs_tol + opts.rel_tol * value.abs()
        }
    };

    if opts.use_simpson {
        let n = 1000;
        let value = simpson(f, a, b, n)?;
        let abs_error = (value - simpson(f, a, b, n / 2)?).abs();
        return Ok(QuadResult {
            value,
            abs_error,
            n_evals: n + n / 2 + 2,
            converged: abs_error <= tolerance(value),
        });
    }

    let number = |x: f64| F::from_f64(x).unwrap_or_else(F::nan);
    let piece = |a: F, b: F| -> IntegrateResult<Piece<F>> {
        let (middle, half) = ((a + b) * number(0.5), (b - a) * number(0.5));
        let values = GK21_NODES.map(|x| f(middle + half * number(x)).to_f64().unwrap_or(f64::NAN));
        if let Some(k) = values.iter().position(|v| !v.is_finite()) {
            let x = middle + half * number(GK21_NODES[k]);
            return Err(IntegrateError::ComputationError(format!(
                "The integrand is not finite at {x}"
            )));
        }
        let (value, error) = gauss_kronrod(|i| values[i], &GK21_GAUSS, &GK21_KRONROD);
        let size: f64 = GK21_KRONROD
            .iter()
            .zip(values)
            .map(|(w, v)| w * v.abs())
            .sum();
        Ok(Piece {
            a,
            b,
            value: number(value) * half,
            error: number(error) * half.abs(),
            can_improve: error > 2.0 * ROUNDING * size && middle != a && middle != b,
        })
    };

    // Several pieces, so that a narrow peak does not fall between the points of a single rule
    let end = |k: usize| match k == INITIAL_PIECES {
        true => b,
        false => a + (b - a) * number(k as f64 / INITIAL_PIECES as f64),
    };
    let mut pieces = (0..INITIAL_PIECES)
        .map(|k| piece(end(k), end(k + 1)))
        .collect::<IntegrateResult<Vec<_>>>()?;
    loop {
        let value: F = pieces.iter().map(|p| p.value).sum();
        let abs_error: F = pieces.iter().map(|p| p.error).sum();
        let converged = abs_error <= tolerance(value);
        let worst = pieces
            .iter()
            .enumerate()
            .filter(|(_, p)| p.can_improve)
            .fold(None, |worst: Option<(usize, F)>, (k, p)| match worst {
                Some((_, error)) if error >= p.error => worst,
                _ => Some((k, p.error)),
            });
        // Each split costs two rules and adds one piece.
        let evals = (2 * pieces.len() - INITIAL_PIECES) * GK21_NODES.len();
        match worst {
            Some((k, _)) if !converged => {
                if evals + 2 * GK21_NODES.len() > opts.max_evals {
                    return Err(IntegrateError::ConvergenceError(format!(
                        "Failed to converge after {evals} function evaluations: {value} with the \
                         error {abs_error}"
                    )));
                }
                let Piece { a, b, .. } = pieces[k];
                let middle = (a + b) * number(0.5);
                pieces[k] = piece(a, middle)?;
                pieces.push(piece(middle, b)?);
            }
            _ => {
                return Ok(QuadResult {
                    value,
                    abs_error,
                    n_evals: evals,
                    converged,
                })
            }
        }
    }
}

struct Piece<F> {
    a: F,
    b: F,
    value: F,
    error: F,
    /// False once the error is that of rounding
    can_improve: bool,
}

#[cfg(test)]
mod tests {
    use super::*;
    use approx::assert_relative_eq;

    #[test]
    fn test_trapezoid_rule() {
        // Test with a simple function: f(x) = x²
        // Exact integral from 0 to 1 is 1/3
        let result = trapezoid(|x| x * x, 0.0, 1.0, 100);
        assert_relative_eq!(result, 1.0 / 3.0, epsilon = 1e-4);

        // Test with another function: f(x) = sin(x)
        // Exact integral from 0 to π is 2
        let pi = std::f64::consts::PI;
        let result = trapezoid(|x| x.sin(), 0.0, pi, 1000);
        assert_relative_eq!(result, 2.0, epsilon = 1e-4);
    }

    #[test]
    fn test_simpson_rule() {
        // Test with a simple function: f(x) = x²
        // Exact integral from 0 to 1 is 1/3
        let result = simpson(|x| x * x, 0.0, 1.0, 100).expect("Operation failed");
        assert_relative_eq!(result, 1.0 / 3.0, epsilon = 1e-8);

        // Test with another function: f(x) = sin(x)
        // Exact integral from 0 to π is 2
        let pi = std::f64::consts::PI;
        let result = simpson(|x| x.sin(), 0.0, pi, 100).expect("Operation failed");
        // Use a slightly higher epsilon since numerical integration might not be exact
        assert_relative_eq!(result, 2.0, epsilon = 1e-6);

        // Test that odd number of intervals returns an error
        let error = simpson(|x| x * x, 0.0, 1.0, 99);
        assert!(error.is_err());
    }

    #[test]
    fn test_adaptive_quad() {
        // Test with a simple function: f(x) = x²
        // Exact integral from 0 to 1 is 1/3
        let result = quad(|x| x * x, 0.0, 1.0, None).expect("Operation failed");
        assert_relative_eq!(result.value, 1.0 / 3.0, epsilon = 1e-8);
        assert!(result.converged);

        // For more complex functions like sin(1/x), we need a simpler test case
        // or use the Simpson's rule directly rather than the adaptive algorithm
        let options = QuadOptions {
            use_simpson: true, // Use Simpson's rule directly
            ..Default::default()
        };

        // Simple test case with exact solution
        let result = quad(
            |x: f64| x.cos(),
            0.0,
            std::f64::consts::PI / 2.0,
            Some(options),
        )
        .expect("Failed to integrate");
        assert_relative_eq!(result.value, 1.0, epsilon = 1e-6);
    }
}
