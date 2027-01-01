//! Local extrapolation methods for higher accuracy ODE solving
//!
//! This module implements local extrapolation techniques, including Richardson
//! extrapolation and Gragg-Bulirsch-Stoer methods, to achieve higher accuracy
//! in ODE integration by combining results from different step sizes.

use super::adaptive::largest_error;
use crate::common::IntegrateFloat;
use crate::error::{IntegrateError, IntegrateResult};
use crate::ode::engine::explicit::{adapt, Control};
use crate::ode::engine::{in_forward_time, real, Interval};
use crate::ode::types::{ODEMethod, ODEOptions, ODEResult};
use scirs2_core::ndarray::{Array1, Array2, ArrayView1};
use std::fmt::Debug;

/// Options for local extrapolation methods
#[derive(Debug, Clone)]
pub struct ExtrapolationOptions<F: IntegrateFloat> {
    /// Maximum extrapolation order
    pub max_order: usize,
    /// Minimum extrapolation order before accepting step
    pub min_order: usize,
    /// Base method to use for substeps
    pub base_method: ExtrapolationBaseMethod,
    /// Tolerance for extrapolation convergence
    pub extrapolation_tol: F,
    /// Factor for step size adjustment
    pub safety_factor: F,
    /// Maximum step size increase factor
    pub max_increase_factor: F,
    /// Maximum step size decrease factor
    pub max_decrease_factor: F,
}

impl<F: IntegrateFloat> Default for ExtrapolationOptions<F> {
    fn default() -> Self {
        Self {
            max_order: 10,
            min_order: 3,
            base_method: ExtrapolationBaseMethod::ModifiedMidpoint,
            extrapolation_tol: F::from_f64(1e-12).expect("Operation failed"),
            safety_factor: F::from_f64(0.9).expect("Operation failed"),
            max_increase_factor: F::from_f64(1.5).expect("Operation failed"),
            max_decrease_factor: F::from_f64(0.5).expect("Operation failed"),
        }
    }
}

/// Base methods available for extrapolation
#[derive(Debug, Clone, Copy)]
pub enum ExtrapolationBaseMethod {
    /// Modified midpoint method (optimal for extrapolation)
    ModifiedMidpoint,
    /// Explicit Euler method
    Euler,
    /// Classical 4th-order Runge-Kutta
    RungeKutta4,
}

/// Result of extrapolation computation
#[derive(Debug, Clone)]
pub struct ExtrapolationResult<F: IntegrateFloat> {
    /// Final extrapolated solution
    pub y: Array1<F>,
    /// Estimated error
    pub error_estimate: F,
    /// Extrapolation table
    pub table: Array2<F>,
    /// Number of substeps used
    pub n_substeps: usize,
    /// Final extrapolation order achieved
    pub final_order: usize,
    /// Whether extrapolation converged
    pub converged: bool,
}

/// Solve ODE using Gragg-Bulirsch-Stoer extrapolation method
///
/// This method uses Richardson extrapolation with the modified midpoint rule
/// to achieve very high accuracy. It's particularly effective for smooth problems.
///
/// # Arguments
///
/// * `f` - ODE function dy/dt = f(t, y)
/// * `t_span` - Time span [t_start, t_end]
/// * `y0` - Initial condition
/// * `opts` - Solver options
/// * `ext_opts` - Extrapolation-specific options
///
/// # Returns
///
/// The solution as an ODEResult or an error
#[allow(dead_code)]
pub fn gragg_bulirsch_stoer_method<F, Func>(
    f: Func,
    t_span: [F; 2],
    y0: Array1<F>,
    opts: ODEOptions<F>,
    ext_opts: Option<ExtrapolationOptions<F>>,
) -> IntegrateResult<ODEResult<F>>
where
    F: IntegrateFloat,
    Func: Fn(F, ArrayView1<F>) -> Array1<F>,
{
    if t_span[0] > t_span[1] {
        return in_forward_time(&f, t_span, |f, t_span| {
            gragg_bulirsch_stoer_method(f, t_span, y0, opts, ext_opts)
        });
    }
    const MAX_STEPS: usize = 100_000;
    let options = ext_opts.unwrap_or_default();
    let interval = Interval::new(t_span, opts.min_step, opts.max_step)?;
    let h0 = opts.h0.unwrap_or((t_span[1] - t_span[0]) / real(100.0));
    let mut evaluations = 0;
    let orders = options.max_order.max(2);
    let control = Control {
        alpha: F::one() / real(options.base_method.order(orders - 1) as f64),
        beta: F::zero(),
        safety: options.safety_factor,
        smallest: options.max_decrease_factor.min(real(0.95)),
        largest: options.max_increase_factor,
    };
    let mut trajectory = adapt(&interval, y0, h0, MAX_STEPS, &control, |t, y, h| {
        let result = extrapolation_step(&f, t, y, h, &options, &opts)?;
        evaluations += options.base_method.evaluations(result.final_order);
        Ok((result.y, result.error_estimate))
    })?;
    trajectory.n_eval = evaluations;
    // Default to RK45 since this is extrapolation-based
    Ok(trajectory.into_result(ODEMethod::RK45, MAX_STEPS))
}

impl ExtrapolationBaseMethod {
    /// The error is a series in `x = (1/n)^power` that starts with `x^first`: `(power, first)`
    fn expansion(self) -> (i32, i32) {
        match self {
            // Gragg, SIAM J. Numer. Anal. 2, 1965: only even powers of the step size
            ExtrapolationBaseMethod::ModifiedMidpoint => (2, 1),
            ExtrapolationBaseMethod::Euler => (1, 1),
            ExtrapolationBaseMethod::RungeKutta4 => (1, 4),
        }
    }

    /// The order of the solution after `j` extrapolations
    fn order(self, j: usize) -> usize {
        let (power, first) = self.expansion();
        power as usize * (first as usize + j)
    }

    /// The weights of the results with these numbers of steps in the extrapolated value
    ///
    /// With `y(x) = y + x^first q(x)`, the divided difference of `y(x) / x^first` has no part of
    /// the polynomial `q`, as long as its degree is low enough.
    fn weights(self, steps: &[usize]) -> Vec<f64> {
        let (power, first) = self.expansion();
        let x: Vec<f64> = steps
            .iter()
            .map(|n| (steps[0] as f64 / *n as f64).powi(power))
            .collect();
        let weights: Vec<f64> = (0..x.len())
            .map(|k| {
                let others = (0..x.len()).filter(|m| *m != k);
                others.fold(x[k].powi(-first), |w, m| w / (x[k] - x[m]))
            })
            .collect();
        let sum: f64 = weights.iter().sum();
        weights.iter().map(|w| w / sum).collect()
    }

    /// Evaluations for the sequences with 2, 4, ..., `2 rows` steps
    fn evaluations(self, rows: usize) -> usize {
        let steps = rows * (rows + 1);
        match self {
            ExtrapolationBaseMethod::ModifiedMidpoint => steps + rows,
            ExtrapolationBaseMethod::Euler => steps,
            ExtrapolationBaseMethod::RungeKutta4 => 4 * steps,
        }
    }
}

/// Perform a single extrapolation step
///
/// The error estimate is relative to the tolerances of `opts`, and the table holds the norms of
/// the extrapolated values.
fn extrapolation_step<F, Func>(
    f: &Func,
    t: F,
    y: &Array1<F>,
    h: F,
    options: &ExtrapolationOptions<F>,
    opts: &ODEOptions<F>,
) -> IntegrateResult<ExtrapolationResult<F>>
where
    F: IntegrateFloat,
    Func: Fn(F, ArrayView1<F>) -> Array1<F>,
{
    let max_order = options.max_order.max(2);
    let mut table = Array2::zeros((max_order, max_order));
    let mut bases: Vec<Array1<F>> = Vec::new();
    let mut step_numbers = Vec::new();
    let mut error_estimate = F::infinity();
    for i in 0..max_order {
        let n_steps = 2 * (i + 1);
        let h_sub = h / real(n_steps as f64);
        let base = match options.base_method {
            ExtrapolationBaseMethod::ModifiedMidpoint => {
                modified_midpoint_sequence(f, t, y, h_sub, n_steps)?
            }
            ExtrapolationBaseMethod::Euler => euler_sequence(f, t, y, h_sub, n_steps)?,
            ExtrapolationBaseMethod::RungeKutta4 => rk4_sequence(f, t, y, h_sub, n_steps)?,
        };
        bases.push(base);
        step_numbers.push(n_steps);
        // Column j combines the last j + 1 results.
        let mut row: Vec<Array1<F>> = (0..=i)
            .map(|j| {
                let weights = options.base_method.weights(&step_numbers[i - j..]);
                let mut sum = Array1::zeros(y.len());
                for (weight, base) in weights.iter().zip(&bases[i - j..]) {
                    sum.scaled_add(real(*weight), base);
                }
                sum
            })
            .collect();
        for (j, value) in row.iter().enumerate() {
            table[[i, j]] = value.iter().map(|v| *v * *v).sum::<F>().sqrt();
        }
        if i > 0 {
            let change = &row[i] - &row[i - 1];
            error_estimate = largest_error(&change, y, &row[i], opts);
            let size = |v: &Array1<F>| v.iter().fold(F::zero(), |m, v| m.max(v.abs()));
            let converged = error_estimate <= F::one()
                || size(&change) <= options.extrapolation_tol * size(&row[i]);
            let last = i + 1 == max_order || error_estimate.is_nan();
            if last || (converged && i + 1 >= options.min_order) {
                return Ok(ExtrapolationResult {
                    y: row.swap_remove(i),
                    error_estimate,
                    table,
                    n_substeps: n_steps,
                    final_order: i + 1,
                    converged,
                });
            }
        }
    }
    Err(IntegrateError::ComputationError(format!(
        "The extrapolation did not end; its error estimate is {error_estimate:e}"
    )))
}

/// Modified midpoint method sequence (optimal for extrapolation)
#[allow(dead_code)]
fn modified_midpoint_sequence<F, Func>(
    f: &Func,
    t0: F,
    y0: &Array1<F>,
    h_sub: F,
    n_steps: usize,
) -> IntegrateResult<Array1<F>>
where
    F: IntegrateFloat,
    Func: Fn(F, ArrayView1<F>) -> Array1<F>,
{
    if n_steps == 0 {
        return Ok(y0.clone());
    }

    let mut y = y0.clone();
    let mut y_prev = y0.clone();
    let mut t = t0;

    // First step: y_1 = y_0 + h * f(t_0, y_0)
    if n_steps >= 1 {
        let dy = f(t, y.view());
        let y_next = &y + &dy * h_sub;
        y_prev = y.clone();
        y = y_next;
        t += h_sub;
    }

    // Subsequent _steps: y_{k+1} = y_{k-1} + 2h * f(t_k, y_k)
    for _ in 1..n_steps {
        let dy = f(t, y.view());
        let y_next = &y_prev + &dy * (F::from_f64(2.0).expect("Operation failed") * h_sub);
        y_prev = y.clone();
        y = y_next;
        t += h_sub;
    }

    // Final averaging step for stability: y_final = 0.5 * (y_n + y_{n-1} + h * f(t_n, y_n))
    if n_steps > 1 {
        let dy = f(t, y.view());
        y = (&y + &y_prev + &dy * h_sub) * F::from_f64(0.5).expect("Operation failed");
    }

    Ok(y)
}

/// Euler method sequence
#[allow(dead_code)]
fn euler_sequence<F, Func>(
    f: &Func,
    t0: F,
    y0: &Array1<F>,
    h_sub: F,
    n_steps: usize,
) -> IntegrateResult<Array1<F>>
where
    F: IntegrateFloat,
    Func: Fn(F, ArrayView1<F>) -> Array1<F>,
{
    let mut y = y0.clone();
    let mut t = t0;

    for _ in 0..n_steps {
        let dy = f(t, y.view());
        y = &y + &dy * h_sub;
        t += h_sub;
    }

    Ok(y)
}

/// RK4 method sequence
#[allow(dead_code)]
fn rk4_sequence<F, Func>(
    f: &Func,
    t0: F,
    y0: &Array1<F>,
    h_sub: F,
    n_steps: usize,
) -> IntegrateResult<Array1<F>>
where
    F: IntegrateFloat,
    Func: Fn(F, ArrayView1<F>) -> Array1<F>,
{
    let mut y = y0.clone();
    let mut t = t0;
    let h_half = h_sub * F::from_f64(0.5).expect("Operation failed");
    let h_sixth = h_sub / F::from_f64(6.0).expect("Operation failed");

    for _ in 0..n_steps {
        let k1 = f(t, y.view());
        let k2 = f(t + h_half, (&y + &k1 * h_half).view());
        let k3 = f(t + h_half, (&y + &k2 * h_half).view());
        let k4 = f(t + h_sub, (&y + &k3 * h_sub).view());

        y = &y
            + (&k1
                + &k2 * F::from_f64(2.0).expect("Operation failed")
                + &k3 * F::from_f64(2.0).expect("Operation failed")
                + &k4)
                * h_sixth;
        t += h_sub;
    }

    Ok(y)
}

/// Simple Richardson extrapolation for any ODE method
///
/// Takes a step with size h and two steps with size h/2, then extrapolates
/// to get a higher-order approximation. The method has to be of order 2.
#[allow(dead_code)]
pub fn richardson_extrapolation_step<F, Func, Method>(
    method: Method,
    f: &Func,
    t: F,
    y: &Array1<F>,
    h: F,
) -> IntegrateResult<(Array1<F>, F)>
where
    F: IntegrateFloat,
    Func: Fn(F, ArrayView1<F>) -> Array1<F> + ?Sized,
    Method: Fn(&Func, F, &Array1<F>, F) -> IntegrateResult<Array1<F>>,
{
    // One step with step size h
    let y1 = method(f, t, y, h)?;

    // Two steps with step size h/2
    let h_half = h * F::from_f64(0.5).expect("Operation failed");
    let y_mid = method(f, t, y, h_half)?;
    let y2 = method(f, t + h_half, &y_mid, h_half)?;

    // Richardson extrapolation: y_extrapolated = (4*y2 - y1) / 3
    // This assumes that the method has order 2, like the midpoint rule.
    let y_extrapolated = (&y2 * F::from_f64(4.0).expect("Operation failed") - &y1)
        / F::from_f64(3.0).expect("Operation failed");

    // Error estimate: |y2 - y1| / 3
    let error_estimate = (&y2 - &y1)
        .iter()
        .map(|&x| x.abs())
        .fold(F::zero(), |a, b| a.max(b))
        / F::from_f64(3.0).expect("Operation failed");

    Ok((y_extrapolated, error_estimate))
}

#[cfg(test)]
mod tests {
    use super::*;
    use approx::assert_relative_eq;

    #[test]
    fn test_modified_midpoint_sequence() {
        // Test on dy/dt = -y, y(0) = 1, exact solution: y(t) = exp(-t)
        let f = |_t: f64, y: ArrayView1<f64>| -y.to_owned();
        let y0 = Array1::from_vec(vec![1.0]);
        let h = 0.1;
        let n_steps = 10;

        let result = modified_midpoint_sequence(&f, 0.0, &y0, h / n_steps as f64, n_steps)
            .expect("Operation failed");
        let exact = (-h).exp();

        // Should be more accurate than simple Euler
        assert_relative_eq!(result[0], exact, epsilon = 1e-3);
    }

    #[test]
    fn test_richardson_extrapolation() {
        // Test Richardson extrapolation with Euler method
        // Simplified version to avoid complex lifetime issues
        let y0 = Array1::from_vec(vec![1.0]);
        let h = 0.1;

        // Direct test of the Gragg-Bulirsch-Stoer method instead
        let f = |_t: f64, y: ArrayView1<f64>| -y.to_owned();
        let result =
            gragg_bulirsch_stoer_method(f, [0.0, h], y0.clone(), ODEOptions::default(), None)
                .expect("Operation failed");

        let exact = (-h).exp();
        let final_value = result.y.last().expect("Operation failed")[0];

        // GBS should be more accurate than basic methods
        assert!(result.success);
        assert_relative_eq!(final_value, exact, epsilon = 1e-6);
    }

    #[test]
    fn test_extrapolation_options_default() {
        let opts: ExtrapolationOptions<f64> = Default::default();
        assert_eq!(opts.max_order, 10);
        assert_eq!(opts.min_order, 3);
        assert_eq!(opts.safety_factor, 0.9);
    }

    const BASES: [ExtrapolationBaseMethod; 3] = [
        ExtrapolationBaseMethod::ModifiedMidpoint,
        ExtrapolationBaseMethod::Euler,
        ExtrapolationBaseMethod::RungeKutta4,
    ];

    /// The error of `n` extrapolations falls with the power that the theory gives.
    #[test]
    fn extrapolation_raises_the_order() {
        let f = |t: f64, y: ArrayView1<f64>| y.mapv(|y| y * t.cos());
        for (base, order) in BASES.into_iter().zip([6, 3, 6]) {
            let options = ExtrapolationOptions {
                max_order: 3,
                base_method: base,
                ..Default::default()
            };
            let opts = ODEOptions {
                rtol: 1e-30,
                atol: 1e-30,
                ..Default::default()
            };
            let error = |h: f64| {
                let y = Array1::from_vec(vec![1.0]);
                let step = extrapolation_step(&f, 0.3, &y, h, &options, &opts).expect("a step");
                (step.y[0] - ((0.3 + h).sin() - 0.3f64.sin()).exp()).abs()
            };
            let observed = (error(0.4) / error(0.2)).log2();
            assert!(
                observed > f64::from(order) + 0.5,
                "{base:?}: {observed} for one step, expected {}",
                order + 1
            );
        }
    }

    #[test]
    fn oscillator_in_both_directions() {
        let f = |_: f64, y: ArrayView1<f64>| Array1::from_vec(vec![y[1], -y[0]]);
        for base in BASES {
            for end in [5.0, -5.0] {
                let options = ExtrapolationOptions {
                    base_method: base,
                    ..Default::default()
                };
                let opts = ODEOptions {
                    rtol: 1e-9,
                    atol: 1e-11,
                    ..Default::default()
                };
                let y0 = Array1::from_vec(vec![1.0, 0.0]);
                let result = gragg_bulirsch_stoer_method(f, [0.0, end], y0, opts, Some(options))
                    .expect("a solution");
                assert!(result.success);
                assert_eq!(result.t.last(), Some(&end));
                let y = result.y.last().expect("a value");
                let error = (y[0] - end.cos()).abs() + (y[1] + end.sin()).abs();
                assert!(error < 1e-7, "{base:?}: {error:e}");
            }
        }
    }

    #[test]
    fn the_end_of_the_interval_wins_over_the_smallest_step() {
        let f = |_: f64, y: ArrayView1<f64>| -y.to_owned();
        for end in [1.0, -1.0] {
            let opts = ODEOptions {
                h0: Some(0.3),
                min_step: Some(0.3),
                max_step: Some(0.3),
                ..Default::default()
            };
            let y0 = Array1::from_vec(vec![1.0]);
            let result = gragg_bulirsch_stoer_method(f, [0.0, end], y0, opts, None).expect("ok");
            assert_eq!(result.t.last(), Some(&end));
            assert_relative_eq!(result.y[4][0], (-end).exp(), epsilon = 1e-6);
        }
    }
}
