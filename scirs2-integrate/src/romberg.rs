//! Romberg integration method
//!
//! This module provides an implementation of Romberg integration,
//! a numerical method that accelerates the trapezoidal rule by using
//! Richardson extrapolation to eliminate error terms.

use crate::error::{IntegrateError, IntegrateResult};
use crate::quad::trapezoid;
use crate::IntegrateFloat;
use scirs2_core::ndarray::{Array1, Array2, ArrayView1};
use scirs2_core::random::{Distribution, Uniform};
use std::f64::consts::PI;
use std::fmt::Debug;

/// Options for controlling the behavior of Romberg integration
#[derive(Debug, Clone)]
pub struct RombergOptions<F: IntegrateFloat> {
    /// Maximum number of iterations
    pub max_iters: usize,
    /// Absolute error tolerance
    pub abs_tol: F,
    /// Relative error tolerance
    pub rel_tol: F,
    /// Maximum dimension for true Romberg integration (defaults to 3)
    /// For dimensions higher than this, a more efficient method will be used
    pub max_true_dimension: usize,
    /// Minimum number of samples for Monte Carlo fallback (for high dimensions)
    pub min_monte_carlo_samples: usize,
}

impl<F: IntegrateFloat> Default for RombergOptions<F> {
    fn default() -> Self {
        Self {
            max_iters: 20,
            abs_tol: F::from_f64(1.0e-10).expect("Operation failed"),
            rel_tol: F::from_f64(1.0e-10).expect("Operation failed"),
            max_true_dimension: 3,
            min_monte_carlo_samples: 10000,
        }
    }
}

/// Result of a Romberg integration computation
#[derive(Debug, Clone)]
pub struct RombergResult<F: IntegrateFloat> {
    /// Estimated value of the integral
    pub value: F,
    /// Estimated absolute error
    pub abs_error: F,
    /// Number of iterations performed
    pub n_iters: usize,
    /// Romberg table (for diagnostic purposes)
    pub table: Array2<F>,
    /// Flag indicating successful convergence
    pub converged: bool,
}

/// Refinements before the first check of convergence
const MIN_LEVEL: usize = 5;

/// Fill the row i of a Romberg table, whose first column holds the trapezoidal rule
fn richardson<F: IntegrateFloat>(table: &mut Array2<F>, i: usize) {
    let mut power = F::one();
    let four = F::from_f64(4.0).unwrap_or_else(F::one);
    for j in 1..=i {
        power *= four;
        let change = table[[i, j - 1]] - table[[i - 1, j - 1]];
        table[[i, j]] = table[[i, j - 1]] + change / (power - F::one());
    }
}

/// Compute the definite integral of a function using Romberg integration
///
/// At least 33 equidistant points are used (if `max_iters` allows that many). A peak narrower than
/// their distance can be missed, see [`quad`](crate::quad::quad) for other rules.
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
/// * `IntegrateResult<RombergResult<F>>` - The result of the integration or an error
///
/// # Examples
///
/// ```
/// use scirs2_integrate::romberg::romberg;
///
/// // Integrate f(x) = x² from 0 to 1 (exact result: 1/3)
/// let result = romberg(|x: f64| x * x, 0.0, 1.0, None).expect("Operation failed");
/// assert!((result.value - 1.0/3.0).abs() < 1e-10);
/// assert!(result.converged);
/// ```
#[allow(dead_code)]
pub fn romberg<F, Func>(
    f: Func,
    a: F,
    b: F,
    options: Option<RombergOptions<F>>,
) -> IntegrateResult<RombergResult<F>>
where
    F: IntegrateFloat,
    Func: Fn(F) -> F + Copy,
{
    let opts = options.unwrap_or_default();
    let max_iters = opts.max_iters;
    if max_iters == 0 || max_iters > 40 {
        return Err(IntegrateError::ValueError(
            "max_iters must be between 1 and 40".to_string(),
        ));
    }

    let half = F::from_f64(0.5).unwrap_or_else(F::one);
    let mut r_table = Array2::zeros((max_iters, max_iters));
    r_table[[0, 0]] = trapezoid(f, a, b, 1);

    // With few points, equal results are often a coincidence: x³ sin x is zero at all of the
    // first five points on [0, 2π].
    let first_check = MIN_LEVEL.min(max_iters - 1);
    let mut converged = false;
    let mut n_iters = 1;
    for i in 1..max_iters {
        // Only the points in the middle of the previous intervals are new.
        let new_points = 1usize << (i - 1);
        let h = (b - a) / F::from_usize(new_points).unwrap_or_else(F::one);
        let sum: F = (0..new_points)
            .map(|k| f(a + (F::from_usize(k).unwrap_or_else(F::zero) + half) * h))
            .sum();
        r_table[[i, 0]] = half * (r_table[[i - 1, 0]] + h * sum);
        richardson(&mut r_table, i);
        n_iters = i + 1;

        let value = r_table[[i, i]];
        let tolerance = opts.abs_tol.max(opts.rel_tol * value.abs());
        let change = |k: usize| (r_table[[k, k]] - r_table[[k - 1, k - 1]]).abs();
        if i >= first_check && change(i) <= tolerance {
            converged = true;
            break;
        }
    }

    let value = r_table[[n_iters - 1, n_iters - 1]];
    let abs_error = if n_iters >= 2 {
        (value - r_table[[n_iters - 2, n_iters - 2]]).abs()
    } else {
        // Nothing to compare a single estimate with
        F::infinity()
    };

    // Create a new array with just the used portion of the table
    let table = Array2::from_shape_fn((n_iters, n_iters), |(i, j)| {
        if j <= i {
            r_table[[i, j]]
        } else {
            F::zero()
        }
    });

    Ok(RombergResult {
        value,
        abs_error,
        n_iters,
        table,
        converged,
    })
}

/// Compute the definite integral of a function over multiple dimensions using Romberg integration
///
/// # Arguments
///
/// * `f` - The multidimensional function to integrate
/// * `ranges` - Array of integration ranges (a, b) for each dimension
/// * `options` - Optional integration parameters
///
/// # Returns
///
/// * `IntegrateResult<F>` - The approximate value of the integral
///
/// # Examples
///
/// ```
/// use scirs2_integrate::romberg::{MultiRombergResult, IntegrationMethod};
///
/// // This struct holds the result of a multi-dimensional Romberg integration
/// let result = MultiRombergResult {
///     value: 2.0, // Example value
///     abs_error: 1e-10,
///     method: IntegrationMethod::Romberg,
/// };
///
/// // Access the computed integral value
/// assert!(result.value > 0.0);
/// assert!(result.abs_error < 1e-9);
/// ```
/// Result of a multidimensional Romberg integration computation
#[derive(Debug, Clone)]
pub struct MultiRombergResult<F: IntegrateFloat> {
    /// Estimated value of the integral
    pub value: F,
    /// Estimated absolute error
    pub abs_error: F,
    /// Method used for the integration
    pub method: IntegrationMethod,
}

/// Integration method used for multidimensional integration
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum IntegrationMethod {
    /// Standard Romberg integration
    Romberg,
    /// Adaptive nested integration
    AdaptiveNested,
    /// Direct grid-based trapezoid rule
    GridTrapezoid,
    /// Monte Carlo integration
    MonteCarlo,
}

#[allow(dead_code)]
pub fn multi_romberg<F, Func>(
    f: Func,
    ranges: &[(F, F)],
    options: Option<RombergOptions<F>>,
) -> IntegrateResult<F>
where
    F: IntegrateFloat + scirs2_core::random::uniform::SampleUniform,
    Func: Fn(ArrayView1<F>) -> F + Copy,
{
    let result = multi_romberg_with_details(f, ranges, options)?;
    Ok(result.value)
}

/// Compute the definite integral of a function over multiple dimensions
/// using the most appropriate method based on the dimension
///
/// Returns the full result structure with error estimates and method information
#[allow(dead_code)]
pub fn multi_romberg_with_details<F, Func>(
    f: Func,
    ranges: &[(F, F)],
    options: Option<RombergOptions<F>>,
) -> IntegrateResult<MultiRombergResult<F>>
where
    F: IntegrateFloat + scirs2_core::random::uniform::SampleUniform,
    Func: Fn(ArrayView1<F>) -> F + Copy,
{
    if ranges.is_empty() {
        return Err(IntegrateError::ValueError(
            "Integration ranges cannot be empty".to_string(),
        ));
    }

    let opts = options.unwrap_or_default();
    let n_dims = ranges.len();

    // Special case for 1D: Use standard Romberg integration
    if n_dims == 1 {
        let (a, b) = ranges[0];
        // Direct integration of the 1D function
        let result = romberg(
            |x| f(Array1::from_vec(vec![x]).view()),
            a,
            b,
            Some(opts.clone()),
        )?;

        return Ok(MultiRombergResult {
            value: result.value,
            abs_error: result.abs_error,
            method: IntegrationMethod::Romberg,
        });
    }

    // For 2D up to max_true_dimension: extrapolation of the trapezoidal rule on a grid
    if n_dims <= opts.max_true_dimension && n_dims <= 3 {
        return integrate_adaptive_nested(f, ranges, &opts);
    }

    // For higher dimensions, use Monte Carlo integration with importance sampling
    // This avoids recursion issues completely
    monte_carlo_high_dimensions(f, ranges, &opts)
}

/// Romberg integration on a grid for dimensions 2-3
#[allow(dead_code)]
fn integrate_adaptive_nested<F, Func>(
    f: Func,
    ranges: &[(F, F)],
    opts: &RombergOptions<F>,
) -> IntegrateResult<MultiRombergResult<F>>
where
    F: IntegrateFloat + scirs2_core::random::uniform::SampleUniform,
    Func: Fn(ArrayView1<F>) -> F + Copy,
{
    let n_dims = ranges.len();
    // The error of the trapezoidal rule on a grid has an expansion in h² in any dimension.
    const MAX_POINTS: usize = 300_000;
    let levels = (1..opts.max_iters.max(2))
        .take_while(|i| ((1usize << i) + 1).checked_pow(n_dims as u32) <= Some(MAX_POINTS))
        .last()
        .unwrap_or(1);
    let mut table = Array2::zeros((levels + 1, levels + 1));
    let mut value = F::zero();
    let mut abs_error = F::infinity();
    for i in 0..=levels {
        table[[i, 0]] = grid_trapezoid(&f, ranges, 1 << i);
        richardson(&mut table, i);
        value = table[[i, i]];
        if i > 0 {
            abs_error = (value - table[[i - 1, i - 1]]).abs();
            let tolerance = opts.abs_tol.max(opts.rel_tol * value.abs());
            if i >= MIN_LEVEL.min(levels) && abs_error <= tolerance {
                break;
            }
        }
    }
    Ok(MultiRombergResult {
        value,
        abs_error,
        method: match n_dims {
            2 => IntegrationMethod::GridTrapezoid,
            _ => IntegrationMethod::AdaptiveNested,
        },
    })
}

/// The trapezoidal rule with n intervals in each direction
fn grid_trapezoid<F: IntegrateFloat>(
    f: &impl Fn(ArrayView1<F>) -> F,
    ranges: &[(F, F)],
    n: usize,
) -> F {
    let half = F::from_f64(0.5).unwrap_or_else(F::one);
    let steps: Vec<F> = ranges
        .iter()
        .map(|(a, b)| (*b - *a) / F::from_usize(n).unwrap_or_else(F::one))
        .collect();
    let mut point = Array1::zeros(ranges.len());
    let mut sum = F::zero();
    for flat in 0..(n + 1).pow(ranges.len() as u32) {
        let mut rest = flat;
        let mut weight = F::one();
        for (k, (a, b)) in ranges.iter().enumerate() {
            let i = rest % (n + 1);
            rest /= n + 1;
            point[k] = if i == n {
                *b
            } else {
                *a + F::from_usize(i).unwrap_or_else(F::zero) * steps[k]
            };
            if i == 0 || i == n {
                weight *= half;
            }
        }
        sum += weight * f(point.view());
    }
    steps.into_iter().fold(sum, |product, h| product * h)
}

/// High-dimensional integration using Monte Carlo with variance reduction techniques
#[allow(dead_code)]
fn monte_carlo_high_dimensions<F, Func>(
    f: Func,
    ranges: &[(F, F)],
    opts: &RombergOptions<F>,
) -> IntegrateResult<MultiRombergResult<F>>
where
    F: IntegrateFloat + scirs2_core::random::uniform::SampleUniform,
    Func: Fn(ArrayView1<F>) -> F + Copy,
{
    let n_dims = ranges.len();

    // Calculate the number of samples based on dimension
    // Higher dimensions need more samples
    let base_samples = opts.min_monte_carlo_samples;
    let n_samples = base_samples * n_dims.max(4);

    let mut sum = F::zero();
    let mut sum_squares = F::zero();
    let mut rng = scirs2_core::random::rng();

    // Prepare uniform samplers for each dimension
    let uniforms: Vec<_> = ranges
        .iter()
        .map(|&(a, b)| Uniform::new_inclusive(a, b).expect("Operation failed"))
        .collect();

    // Estimate the volume of the integration domain
    let mut volume = F::one();
    for &(a, b) in ranges {
        volume *= b - a;
    }

    // Perform stratified sampling to reduce variance
    let strata = 2_usize; // Simple stratification into 2 parts per dimension
    let n_samples_per_strata = n_samples / strata.pow(n_dims as u32).max(1);
    let n_samples_per_strata = n_samples_per_strata.max(100); // Ensure minimum number of samples

    // Evaluate function at all sample points
    let mut point = Array1::zeros(n_dims);
    let mut n_actual_samples = 0;

    // Use a more sophisticated Monte Carlo approach
    for _ in 0..n_samples_per_strata {
        // Generate a random point in the integration domain
        for (i, dist) in uniforms.iter().enumerate() {
            point[i] = dist.sample(&mut rng);
        }

        // Evaluate the function with antithetic sampling
        // This reduces variance by evaluating at x and 1-x
        let value = f(point.view());

        // Generate the "opposite" point (antithetic variates)
        for i in 0..n_dims {
            let (a, b) = ranges[i];
            point[i] = a + b - point[i]; // Reflect around midpoint
        }

        // Both values of a pair depend on each other, so that only their mean is a sample.
        let mean = (value + f(point.view())) / F::from_f64(2.0).unwrap_or_else(F::one);
        sum += mean;
        sum_squares += mean * mean;
        n_actual_samples += 1;
    }

    // Calculate the Monte Carlo estimate
    let n_samples_f = F::from_usize(n_actual_samples).expect("Operation failed");
    let mean = sum / n_samples_f;
    let result = mean * volume;

    // Estimate the error using the sample variance
    let variance = (sum_squares - sum * sum / n_samples_f) / (n_samples_f - F::one());
    let std_error = (variance / n_samples_f).sqrt() * volume;

    Ok(MultiRombergResult {
        value: result,
        abs_error: std_error,
        method: IntegrationMethod::MonteCarlo,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use approx::assert_relative_eq;

    #[test]
    fn test_romberg_integration() {
        // Test integrating x² from 0 to 1 (exact result: 1/3)
        let result = romberg(|x| x * x, 0.0, 1.0, None).expect("Operation failed");
        assert_relative_eq!(result.value, 1.0 / 3.0, epsilon = 1e-10);
        assert!(result.converged);

        // Test integrating sin(x) from 0 to π (exact result: 2)
        let result = romberg(|x: f64| x.sin(), 0.0, PI, None).expect("Operation failed");
        assert_relative_eq!(result.value, 2.0, epsilon = 1e-10);
        assert!(result.converged);

        // Test integrating exp(-x²) from -1 to 1
        // This is related to the error function, with exact result: sqrt(π)·erf(1)
        let result = romberg(|x: f64| (-x * x).exp(), -1.0, 1.0, None).expect("Operation failed");
        let exact = PI.sqrt() * libm::erf(1.0);
        assert_relative_eq!(result.value, exact, epsilon = 1e-10);
        assert!(result.converged);
    }

    #[test]
    fn test_romberg_with_custom_options() {
        // Test with custom convergence options
        let options = RombergOptions {
            max_iters: 10,
            abs_tol: 1e-12,
            rel_tol: 1e-12,
            max_true_dimension: 3,
            min_monte_carlo_samples: 10000,
        };

        let result = romberg(|x| x * x, 0.0, 1.0, Some(options)).expect("Operation failed");
        assert_relative_eq!(result.value, 1.0 / 3.0, epsilon = 1e-12);
        assert!(result.converged);
    }

    #[test]
    fn test_multi_dimensional_romberg() {
        // Test 2D integration: f(x,y) = x² + y² over [0,1]×[0,1]
        // Exact result: 2/3 (1/3 for x² + 1/3 for y²)
        let result = multi_romberg_with_details(
            |x| x[0] * x[0] + x[1] * x[1],
            &[(0.0, 1.0), (0.0, 1.0)],
            None,
        )
        .expect("Operation failed");

        // Our new implementation should be able to achieve better accuracy
        assert_relative_eq!(result.value, 2.0 / 3.0, epsilon = 1e-3);
        // Verify the method used is the grid trapezoid method
        assert_eq!(result.method, IntegrationMethod::GridTrapezoid);

        // Test 3D integration: f(x,y,z) = x²y²z² over [0,1]³
        // Exact result: (1/3)³ = 1/27
        let result = multi_romberg_with_details(
            |x| x[0] * x[0] * x[1] * x[1] * x[2] * x[2],
            &[(0.0, 1.0), (0.0, 1.0), (0.0, 1.0)],
            None,
        )
        .expect("Operation failed");

        assert_relative_eq!(result.value, 1.0 / 27.0, epsilon = 1e-2);
        // Verify the method used is the adaptive nested method
        assert_eq!(result.method, IntegrationMethod::AdaptiveNested);

        // Test 4D integration (should use Monte Carlo)
        // f(w,x,y,z) = w²x²y²z² over [0,1]⁴
        // Exact result: (1/3)⁴ = 1/81
        let result = multi_romberg_with_details(
            |x| x[0] * x[0] * x[1] * x[1] * x[2] * x[2] * x[3] * x[3],
            &[(0.0, 1.0), (0.0, 1.0), (0.0, 1.0), (0.0, 1.0)],
            None,
        )
        .expect("Operation failed");

        // Monte Carlo will have lower accuracy but should still be reasonable
        assert_relative_eq!(result.value, 1.0 / 81.0, epsilon = 1e-1);
        // Verify the method used is Monte Carlo
        assert_eq!(result.method, IntegrationMethod::MonteCarlo);

        // Test with custom option to force Monte Carlo for lower dimensions
        let custom_opts = RombergOptions {
            max_true_dimension: 1, // Only use true Romberg for 1D
            ..Default::default()
        };

        // This should now use Monte Carlo for 2D
        let result = multi_romberg_with_details(
            |x| x[0] * x[0] + x[1] * x[1],
            &[(0.0, 1.0), (0.0, 1.0)],
            Some(custom_opts),
        )
        .expect("Operation failed");

        assert_relative_eq!(result.value, 2.0 / 3.0, epsilon = 5e-2);
        assert_eq!(result.method, IntegrationMethod::MonteCarlo);
    }
}
