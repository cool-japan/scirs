//! The loop around the steps of the explicit one-step methods

use super::{real, Interval, Trajectory};
use crate::error::IntegrateResult;
use crate::IntegrateFloat;
use scirs2_core::ndarray::Array1;

/// What a step gives: the new value and its error relative to the tolerances
pub(crate) type Attempt<F> = (Array1<F>, F);

/// How the step size follows the errors
///
/// A PI controller (Gustafsson, ACM Trans. Math. Softw. 17, 1991): the factor for the next step is
/// `safety · error^(-alpha) · last_error^(-beta)`.
#[derive(Debug, Clone)]
pub(crate) struct Control<F> {
    pub alpha: F,
    pub beta: F,
    pub safety: F,
    pub smallest: F,
    pub largest: F,
}

/// Take steps of adapted size to the end of the interval
pub(crate) fn adapt<F: IntegrateFloat>(
    interval: &Interval<F>,
    y0: Array1<F>,
    first_step: F,
    max_steps: usize,
    control: &Control<F>,
    mut step: impl FnMut(F, &Array1<F>, F) -> IntegrateResult<Attempt<F>>,
) -> IntegrateResult<Trajectory<F>> {
    let mut trajectory = Trajectory::new(interval.start, y0.clone(), Array1::zeros(0));
    let (mut t, mut y, mut h) = (interval.start, y0, first_step.abs());
    let mut last_error = F::one();
    let mut failed = false;
    trajectory.complete = interval.start == interval.end;
    while !trajectory.complete && trajectory.accepted < max_steps {
        let (size, last) = interval.fit(t, h);
        let (y_new, error) = step(t, &y, size)?;
        if !error.is_finite() || y_new.iter().any(|v| !v.is_finite()) {
            trajectory.rejected += 1;
            failed = true;
            h = interval.shorter(t, size, real(0.1))?;
            continue;
        }
        let kept = error.max(real(1e-10));
        if error > F::one() {
            trajectory.rejected += 1;
            failed = true;
            let factor = control.safety * kept.powf(-control.alpha);
            h = interval.shorter(t, size, factor.max(control.smallest).min(real(0.95)))?;
            continue;
        }
        t = if last { interval.end } else { t + size };
        y = y_new;
        trajectory.accepted += 1;
        trajectory.t.push(t);
        trajectory.y.push(y.clone());
        trajectory.complete = last;
        let factor = control.safety * kept.powf(-control.alpha) * last_error.powf(-control.beta);
        // No increase right after a failure
        let largest = if failed { F::one() } else { control.largest };
        h = size * factor.max(control.smallest).min(largest);
        failed = false;
        last_error = kept;
    }
    Ok(trajectory)
}

/// Take steps of a fixed size; the last one is shorter if the interval is no multiple of it
pub(crate) fn march<F: IntegrateFloat>(
    interval: &Interval<F>,
    y0: Array1<F>,
    h: F,
    max_steps: usize,
    mut step: impl FnMut(F, &Array1<F>, F) -> Array1<F>,
) -> Trajectory<F> {
    let mut trajectory = Trajectory::new(interval.start, y0.clone(), Array1::zeros(0));
    let (mut t, mut y) = (interval.start, y0);
    trajectory.complete = interval.start == interval.end;
    while !trajectory.complete && trajectory.accepted < max_steps {
        let (size, last) = interval.fit(t, h.abs());
        y = step(t, &y, size);
        t = if last { interval.end } else { t + size };
        trajectory.accepted += 1;
        trajectory.t.push(t);
        trajectory.y.push(y.clone());
        if y.iter().any(|v| !v.is_finite()) {
            break;
        }
        trajectory.complete = last;
    }
    trajectory
}
