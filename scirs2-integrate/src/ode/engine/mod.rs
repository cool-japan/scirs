//! The methods behind the ODE, mass matrix and DAE solvers
//!
//! For the implicit ones, all of these problems are written as `G(t, y, y') = 0`. The methods only move forward in
//! time; [`in_forward_time`] turns the others around.

pub(crate) mod explicit;
pub(crate) mod multistep;
pub(crate) mod radau;
pub(crate) mod system;

use crate::error::{IntegrateError, IntegrateResult};
use crate::ode::types::{ODEMethod, ODEOptions, ODEResult};
use crate::IntegrateFloat;
use scirs2_core::ndarray::{Array1, ArrayView1};

pub(crate) fn real<F: IntegrateFloat>(value: f64) -> F {
    F::from_f64(value).unwrap_or_else(F::nan)
}

/// A right-hand side `f(t, y)`
pub(crate) type Rhs<'a, F> = &'a dyn Fn(F, ArrayView1<F>) -> Array1<F>;

#[derive(Debug, Clone)]
pub(crate) struct Settings<F: IntegrateFloat> {
    pub rtol: F,
    pub atol: F,
    pub first_step: Option<F>,
    pub max_step: Option<F>,
    pub min_step: Option<F>,
    pub max_steps: usize,
    pub max_order: Option<usize>,
}

impl<F: IntegrateFloat> Settings<F> {
    pub fn from_options(options: &ODEOptions<F>) -> Self {
        Settings {
            rtol: options.rtol,
            atol: options.atol,
            first_step: options.h0,
            max_step: options.max_step,
            min_step: options.min_step,
            max_steps: options.max_steps,
            max_order: options.max_order,
        }
    }

    /// The tolerance of each component
    pub fn scale(&self, a: &Array1<F>, b: &Array1<F>) -> Array1<F> {
        a.iter()
            .zip(b)
            .map(|(a, b)| {
                let scale = self.atol + self.rtol * a.abs().max(b.abs());
                // Without an absolute tolerance, a component that is zero has to stay so.
                scale.max(F::min_positive_value())
            })
            .collect()
    }
}

/// The interval of integration and the limits of the step size
#[derive(Debug, Clone)]
pub(crate) struct Interval<F: IntegrateFloat> {
    pub start: F,
    pub end: F,
    min_step: Option<F>,
    max_step: F,
}

impl<F: IntegrateFloat> Interval<F> {
    pub fn new(t_span: [F; 2], min_step: Option<F>, max_step: Option<F>) -> IntegrateResult<Self> {
        let [start, end] = t_span;
        if !start.is_finite() || !end.is_finite() || start > end {
            return Err(IntegrateError::ValueError(format!(
                "The interval [{start}, {end}] is not a finite interval forward in time"
            )));
        }
        if max_step.is_some_and(|h| h.is_nan() || h <= F::zero()) {
            return Err(IntegrateError::ValueError(
                "The largest step has to be positive".to_string(),
            ));
        }
        let length = end - start;
        Ok(Interval {
            start,
            end,
            min_step: min_step.map(|h| h.abs()),
            max_step: max_step.unwrap_or(length).min(length),
        })
    }

    /// The smallest step that is allowed at `t`
    pub fn smallest(&self, t: F) -> F {
        self.min_step
            .unwrap_or_else(F::zero)
            .max(real::<F>(16.0) * F::epsilon() * t.abs().max(self.max_step * F::epsilon()))
            .min(self.max_step)
    }

    /// The step to take from `t`, and whether it ends at the end of the interval
    ///
    /// The end counts more than the smallest step: what is left of the interval can be shorter.
    pub fn fit(&self, t: F, h: F) -> (F, bool) {
        let h = h.min(self.max_step).max(self.smallest(t));
        let rest = self.end - t;
        // A step that ends just before the end would leave a rest too short to compute with.
        if h >= rest * (F::one() - real::<F>(1e-10).max(real::<F>(4.0) * F::epsilon())) {
            (rest, true)
        } else {
            (h, false)
        }
    }

    /// The step to try after one of the size `h` has failed
    ///
    /// Gives an error if that one was not longer than the smallest step already.
    pub fn shorter(&self, t: F, h: F, factor: F) -> IntegrateResult<F> {
        let smallest = self.smallest(t);
        if h <= smallest {
            return Err(IntegrateError::StepSizeTooSmall(format!(
                "The tolerances cannot be met at t = {t:e} with the smallest step {smallest:e}"
            )));
        }
        Ok((h * factor).max(smallest))
    }
}

/// How the integration went
#[derive(Debug, Clone)]
pub(crate) struct Trajectory<F: IntegrateFloat> {
    pub t: Vec<F>,
    pub y: Vec<Array1<F>>,
    /// The derivatives at the same times
    pub yp: Vec<Array1<F>>,
    pub accepted: usize,
    pub rejected: usize,
    pub n_eval: usize,
    pub n_lu: usize,
    pub n_jac: usize,
    /// The end of the interval has been reached
    pub complete: bool,
    /// Changes to the methods for stiff problems, and back
    pub switches: [usize; 2],
}

impl<F: IntegrateFloat> Trajectory<F> {
    pub fn new(t: F, y: Array1<F>, yp: Array1<F>) -> Self {
        Trajectory {
            t: vec![t],
            y: vec![y],
            yp: vec![yp],
            accepted: 0,
            rejected: 0,
            n_eval: 0,
            n_lu: 0,
            n_jac: 0,
            complete: false,
            switches: [0; 2],
        }
    }

    pub fn into_result(self, method: ODEMethod, max_steps: usize) -> ODEResult<F> {
        let finite = self
            .y
            .last()
            .is_none_or(|y| y.iter().all(|v| v.is_finite()));
        let message = (!self.complete).then(|| {
            if !finite {
                return "The solution is not finite any more; the step size is too large for the \
                        problem"
                    .to_string();
            }
            format!("Maximum number of steps ({max_steps}) reached before the end of the interval")
        });
        ODEResult {
            t: self.t,
            y: self.y,
            success: self.complete,
            message,
            n_eval: self.n_eval,
            n_steps: self.accepted,
            n_accepted: self.accepted,
            n_rejected: self.rejected,
            n_lu: self.n_lu,
            n_jac: self.n_jac,
            method,
        }
    }
}

/// Solve a problem whose interval may run backward with a method that only goes forward
///
/// With `s = -t`, `y' = f(t, y)` becomes `dy/ds = -f(-s, y)`.
pub(crate) fn in_forward_time<F: IntegrateFloat>(
    f: Rhs<'_, F>,
    t_span: [F; 2],
    solve: impl FnOnce(Rhs<'_, F>, [F; 2]) -> IntegrateResult<ODEResult<F>>,
) -> IntegrateResult<ODEResult<F>> {
    if t_span[0] <= t_span[1] {
        return solve(f, t_span);
    }
    let mirrored = |s: F, y: ArrayView1<F>| f(-s, y).mapv(|v| -v);
    let mut result = solve(&mirrored, [-t_span[0], -t_span[1]])?;
    for t in &mut result.t {
        *t = -*t;
    }
    Ok(result)
}

/// A first step for a method of order one
///
/// Hairer, Nørsett & Wanner, "Solving Ordinary Differential Equations I", section II.4. Where
/// `y'` is not given explicitly, the step is such that `y` changes by half its tolerance.
pub(crate) fn first_step<F: IntegrateFloat>(
    system: &mut dyn system::ImplicitSystem<F>,
    interval: &Interval<F>,
    y0: &Array1<F>,
    slope: &Array1<F>,
    settings: &Settings<F>,
) -> F {
    let scale = settings.scale(y0, y0);
    let length = interval.end - interval.start;
    let (d0, d1) = (rms(y0, &scale), rms(slope, &scale));
    let cautious = (length * real(1e-3)).min(real::<F>(0.5) / d1.max(F::min_positive_value()));
    let tiny = real::<F>(1e-5);
    let guess = if d0 < tiny || d1 < tiny {
        length * real(1e-6)
    } else {
        real::<F>(0.01) * d0 / d1
    }
    .min(interval.max_step);
    let mut y1 = y0.clone();
    y1.scaled_add(guess, slope);
    let Some(next) = system.slope(interval.start + guess, &y1) else {
        return cautious;
    };
    let largest = d1.max(rms(&(next - slope), &scale) / guess);
    if !largest.is_finite() {
        return cautious.min(guess * real(1e-3));
    }
    let step = if largest * length <= real(1e-10) {
        length * real(1e-2)
    } else {
        (real::<F>(0.01) / largest).sqrt().min(guess * real(100.0))
    };
    step.min(length)
}

/// Weighted root mean square
pub(crate) fn rms<F: IntegrateFloat>(v: &Array1<F>, scale: &Array1<F>) -> F {
    if v.is_empty() {
        return F::zero();
    }
    let sum: F = v.iter().zip(scale).map(|(v, s)| (*v / *s).powi(2)).sum();
    (sum / real(v.len() as f64)).sqrt()
}

/// The values at `at` of the Lagrange polynomials of the nodes
pub(crate) fn lagrange<F: IntegrateFloat>(nodes: &[F], at: F) -> Vec<F> {
    (0..nodes.len())
        .map(|i| {
            (0..nodes.len())
                .filter(|&j| j != i)
                .map(|j| (at - nodes[j]) / (nodes[i] - nodes[j]))
                .fold(F::one(), |product, factor| product * factor)
        })
        .collect()
}
