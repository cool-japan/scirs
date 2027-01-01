//! The iteration that all trust-region minimizers share
//!
//! They differ in the way in which the quadratic model is minimized ([`RegionModel`]). With
//! bounds, a step is followed up to the first bound that it meets; the model is then minimized
//! again for the remaining variables (compare Lin & Moré, "Newton's method for large
//! bound-constrained optimization problems", SIAM J. Optim. 9, 1999).

use crate::error::OptimizeError;
use crate::unconstrained::descent::{
    below_rounding, distance_to_bounds, masked, norm, Outcome, Problem, Stopping, CONVERGED,
    MAX_EVALUATIONS, MAX_ITERATIONS,
};
use crate::unconstrained::Options;
use scirs2_core::ndarray::{Array1, Array2};

/// A quadratic model of the function around the current point
pub(crate) trait RegionModel {
    /// Build the model for a new point
    fn set_point(
        &mut self,
        problem: &mut Problem<'_>,
        x: &Array1<f64>,
        f: f64,
        g: &Array1<f64>,
    ) -> Result<(), OptimizeError>;

    /// The product of the Hessian of the model with a vector
    fn times(
        &mut self,
        problem: &mut Problem<'_>,
        v: &Array1<f64>,
    ) -> Result<Array1<f64>, OptimizeError>;

    /// Minimize `g·p + ½ p·H p` for the free variables with `|p| <= radius`
    ///
    /// The second value tells whether the step ends on the boundary.
    fn minimize(
        &mut self,
        problem: &mut Problem<'_>,
        g: &Array1<f64>,
        free: &[bool],
        radius: f64,
    ) -> Result<(Array1<f64>, bool), OptimizeError>;
}

/// Minimizer of a dense model
pub(crate) type DenseSolver = fn(&Array1<f64>, &Array2<f64>, f64) -> (Array1<f64>, bool);

/// A model with the full Hessian
pub(crate) struct DenseModel {
    solver: DenseSolver,
    hess: Array2<f64>,
}

impl DenseModel {
    pub fn new(solver: DenseSolver) -> Self {
        DenseModel {
            solver,
            hess: Array2::zeros((0, 0)),
        }
    }
}

impl RegionModel for DenseModel {
    fn set_point(
        &mut self,
        problem: &mut Problem<'_>,
        x: &Array1<f64>,
        _f: f64,
        _g: &Array1<f64>,
    ) -> Result<(), OptimizeError> {
        self.hess = problem.hessian(x)?;
        Ok(())
    }

    fn times(
        &mut self,
        _problem: &mut Problem<'_>,
        v: &Array1<f64>,
    ) -> Result<Array1<f64>, OptimizeError> {
        Ok(self.hess.dot(v))
    }

    fn minimize(
        &mut self,
        _problem: &mut Problem<'_>,
        g: &Array1<f64>,
        free: &[bool],
        radius: f64,
    ) -> Result<(Array1<f64>, bool), OptimizeError> {
        let index: Vec<usize> = (0..g.len()).filter(|&i| free[i]).collect();
        if index.len() == g.len() {
            return Ok((self.solver)(g, &self.hess, radius));
        }
        let small_g: Array1<f64> = index.iter().map(|&i| g[i]).collect();
        let small_h = Array2::from_shape_fn((index.len(), index.len()), |(i, j)| {
            self.hess[[index[i], index[j]]]
        });
        let (small, hits) = (self.solver)(&small_g, &small_h, radius);
        let mut step = Array1::zeros(g.len());
        for (&i, &value) in index.iter().zip(&small) {
            step[i] = value;
        }
        Ok((step, hits))
    }
}

/// Radii and thresholds
#[derive(Debug, Clone)]
pub(crate) struct Region {
    pub initial: f64,
    pub max: f64,
    pub min: f64,
    /// Ratio of actual to predicted decrease above which a step is taken
    pub accept: f64,
    pub shrink_below: f64,
    pub grow_above: f64,
    pub shrink: f64,
    pub grow: f64,
}

impl Region {
    pub fn from_options(options: &Options) -> Self {
        Region {
            initial: options.trust_radius.unwrap_or(1.0),
            max: options.max_trust_radius.unwrap_or(1000.0),
            min: options.min_trust_radius.unwrap_or(1e-10),
            accept: options.trust_eta.unwrap_or(1e-4).clamp(0.0, 0.24),
            shrink_below: 0.25,
            grow_above: 0.75,
            shrink: 0.25,
            grow: 2.0,
        }
    }
}

fn model_decrease(g: &Array1<f64>, step: &Array1<f64>, h_step: &Array1<f64>) -> f64 {
    -g.dot(step) - 0.5 * step.dot(h_step)
}

/// The step along the bent gradient path with a sufficient decrease of the model
fn cauchy_step(
    problem: &mut Problem<'_>,
    model: &mut dyn RegionModel,
    x: &Array1<f64>,
    g: &Array1<f64>,
    free: &[bool],
    radius: f64,
) -> Result<(Array1<f64>, f64), OptimizeError> {
    let down = -masked(g, free);
    let length = norm(&down);
    let hd = model.times(problem, &down)?;
    let curvature = down.dot(&hd);
    let mut t = radius / length;
    if curvature > 0.0 {
        t = t.min(length * length / curvature);
    }
    let mut last = (Array1::zeros(x.len()), 0.0);
    for _ in 0..40 {
        let step = &problem.projected(x + &(&down * t)) - x;
        let h_step = model.times(problem, &step)?;
        let decrease = model_decrease(g, &step, &h_step);
        if decrease >= -0.01 * g.dot(&step) {
            return Ok((step, decrease));
        }
        last = (step, decrease);
        t *= 0.25;
    }
    Ok(last)
}

/// A step in the box and in the trust region, and the decrease of the model
fn region_step(
    problem: &mut Problem<'_>,
    model: &mut dyn RegionModel,
    x: &Array1<f64>,
    g: &Array1<f64>,
    free: &[bool],
    radius: f64,
) -> Result<(Array1<f64>, f64, bool), OptimizeError> {
    let (step, hits) = model.minimize(problem, &masked(g, free), free, radius)?;
    if !problem.is_bounded() {
        let h_step = model.times(problem, &step)?;
        let decrease = model_decrease(g, &step, &h_step);
        return Ok((step, decrease, hits));
    }

    let mut free_now = free.to_vec();
    let mut total: Array1<f64> = Array1::zeros(x.len());
    let mut part = step;
    let mut hits = hits;
    loop {
        let here = x + &total;
        let t = distance_to_bounds(problem, &here, &part).min(1.0);
        total.scaled_add(t, &part);
        if t >= 1.0 {
            break;
        }
        let here = x + &total;
        let mut any = false;
        for i in 0..x.len() {
            let (lower, upper) = problem.limits(i);
            let room = if part[i] > 0.0 {
                upper - here[i]
            } else if part[i] < 0.0 {
                here[i] - lower
            } else {
                continue;
            };
            if room <= 1e-12 * (1.0 + here[i].abs()) {
                let bound = if part[i] > 0.0 { upper } else { lower };
                total[i] = bound - x[i];
                free_now[i] = false;
                any = true;
            }
        }
        let left = radius - norm(&total);
        if !any || !free_now.contains(&true) || left <= 1e-3 * radius {
            break;
        }
        let gradient = masked(&(g + &model.times(problem, &total)?), &free_now);
        if norm(&gradient) == 0.0 {
            break;
        }
        (part, hits) = model.minimize(problem, &gradient, &free_now, left)?;
    }
    let total = &problem.projected(x + &total) - x;
    let h_total = model.times(problem, &total)?;
    let decrease = model_decrease(g, &total, &h_total);
    let (cauchy, cauchy_decrease) = cauchy_step(problem, model, x, g, free, radius)?;
    if decrease >= 0.1 * cauchy_decrease && decrease > 0.0 {
        Ok((total, decrease, hits))
    } else {
        let hits = norm(&cauchy) >= 0.99 * radius;
        Ok((cauchy, cauchy_decrease, hits))
    }
}

/// Minimize with a model that is trusted in a ball around the current point
pub(crate) fn minimize_in_regions(
    problem: &mut Problem<'_>,
    x0: Array1<f64>,
    stopping: &Stopping,
    region: &Region,
    model: &mut dyn RegionModel,
) -> Result<(Outcome, f64), OptimizeError> {
    let mut x = problem.start(x0)?;
    let mut f = problem.value(&x);
    if !f.is_finite() {
        return Err(OptimizeError::ComputationError(
            "Initial function value is not finite".to_string(),
        ));
    }
    let mut g = problem.gradient(&x, f)?;
    let mut radius = region.initial.min(region.max);
    let mut stale = true;
    let mut stalls = 0;
    let mut nit = 0;

    let (success, message) = loop {
        let free = problem.free(&x, &g);
        let g_norm = norm(&masked(&g, &free));
        if g_norm <= stopping.gtol {
            break (true, CONVERGED.to_string());
        }
        if nit >= stopping.max_iter {
            break (false, MAX_ITERATIONS.to_string());
        }
        if stopping.out_of_evaluations(problem.nfev) {
            break (false, MAX_EVALUATIONS.to_string());
        }
        if stale {
            model.set_point(problem, &x, f, &g)?;
            stale = false;
        }
        nit += 1;

        let (step, predicted, hits) = region_step(problem, model, &x, &g, &free, radius)?;
        let length = norm(&step);
        let x_new = problem.projected(&x + &step);
        if x_new == x || !(predicted > 0.0) {
            break (
                below_rounding(predicted, f),
                format!("No further decrease of the model; the gradient norm is {g_norm:.3e}"),
            );
        }
        let f_new = problem.value(&x_new);
        let actual = f - f_new;
        // Where both are lost in rounding errors, the ratio says nothing about the model.
        let ratio = if below_rounding(actual, f) && below_rounding(predicted, f) {
            1.0
        } else if f_new.is_finite() {
            actual / predicted
        } else {
            f64::NEG_INFINITY
        };

        if ratio < region.shrink_below {
            radius = region.shrink * length.min(radius);
        } else if ratio > region.grow_above && hits {
            radius = (region.grow * radius).min(region.max);
        }
        if ratio > region.accept {
            x = x_new;
            f = f_new;
            g = problem.gradient(&x, f)?;
            stale = true;
            if stopping.stalled(actual, f, length, &x) {
                stalls += 1;
            } else {
                stalls = 0;
            }
            if stalls >= 3 {
                break (true, CONVERGED.to_string());
            }
        }
        if radius < region.min {
            break (
                below_rounding(predicted, f),
                format!(
                    "The trust region became smaller than {:.1e}; the gradient norm is {g_norm:.3e}",
                    region.min
                ),
            );
        }
    };

    Ok((
        Outcome {
            x,
            f,
            g,
            nit,
            success,
            message,
        },
        radius,
    ))
}
