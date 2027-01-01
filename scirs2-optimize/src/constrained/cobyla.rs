//! COBYLA (Constrained Optimization BY Linear Approximations) algorithm

use super::nlp::{box_of, rows_of, Nlp, Values};
use super::qp_core::{solve_elastic, LinearRow};
use crate::constrained::{Constraint, Options};
use crate::error::{OptimizeError, OptimizeResult};
use crate::result::OptimizeResults;
use crate::unconstrained::descent::{CONVERGED, MAX_EVALUATIONS};
use scirs2_core::ndarray::{Array1, Array2, ArrayBase, Data, Ix1};
use scirs2_core::validation::check_finite;

/// Distance of the interpolation points at the start
const FIRST_RADIUS: f64 = 1.0;

/// COBYLA optimizer for constrained optimization
///
/// COBYLA is a numerical optimization method for constrained problems where
/// the objective function and the constraints are not required to be differentiable.
/// It interpolates them linearly at the corners of a simplex, minimizes the linear
/// functions within a trust region, and makes simplex and region smaller when that brings
/// nothing more.
///
/// Linear functions know nothing about curvature, so that the method is slow in curved
/// valleys. `Options::maxiter` limits the number of points at which the functions are
/// evaluated (default: 2000 times the number of variables).
///
/// # Arguments
///
/// * `func` - The objective function to minimize
/// * `x0` - Initial guess for the solution
/// * `constraints` - Vector of constraint functions
/// * `options` - Optimization options
///
/// # References
///
/// Powell, M. J. D. (1994). "A Direct Search Optimization Method That Models
/// the Objective and Constraint Functions by Linear Interpolation."
/// In Advances in Optimization and Numerical Analysis, pp. 51-67.
#[allow(dead_code)]
pub fn minimize_cobyla<F, S>(
    func: F,
    x0: &ArrayBase<S, Ix1>,
    constraints: &[Constraint],
    options: &Options,
) -> OptimizeResult<OptimizeResults<f64>>
where
    F: Fn(&[f64]) -> f64,
    S: Data<Elem = f64>,
{
    for (i, &val) in x0.iter().enumerate() {
        check_finite(val, format!("x0[{}]", i))?;
    }
    let n = x0.len();
    let fun = |x: &[f64]| func(x);
    let mut nlp = Nlp::new(
        n,
        &fun,
        None,
        None,
        rows_of(constraints),
        box_of(constraints, n)?,
        0.0,
    );
    let max_points = options.maxiter.unwrap_or(2000 * n);
    let last_radius = options.ftol.unwrap_or(1e-8).clamp(1e-10, 1e-2);
    let ctol = options.ctol.unwrap_or(1e-8);

    let start = nlp.start(&x0.to_vec())?;
    let first = nlp.values(start);
    if !first.f.is_finite() || first.c.iter().any(|v| !v.is_finite()) {
        return Err(OptimizeError::ComputationError(
            "The functions are not finite at the initial guess".to_string(),
        ));
    }

    let mut search = Search {
        best: first,
        penalty: 1.0,
        iterations: 0,
    };
    // A radius can become small because the simplex got stuck in a curved valley. Only a
    // minimum withstands a new and larger simplex.
    let mut radius = FIRST_RADIUS;
    let mut finished = search.run(&mut nlp, radius, last_radius, max_points);
    while finished {
        let before = (search.best.clone(), search.merit(&search.best, &nlp));
        radius = (0.1 * radius).max(1e3 * last_radius);
        finished = search.run(&mut nlp, radius, last_radius, max_points);
        let moved = largest(&(&search.best.x - &before.0.x));
        let gained = search.merit(&before.0, &nlp) - search.merit(&search.best, &nlp);
        if moved <= 1e-6 * (1.0 + largest(&search.best.x))
            || gained <= 1e-12 * (1.0 + search.best.f.abs())
        {
            break;
        }
    }

    let violation = largest(&nlp.violations(&search.best.c));
    let allowed = ctol.max(10.0 * last_radius);
    let success = finished && violation <= allowed;
    let message = if success {
        CONVERGED.to_string()
    } else if finished {
        format!("Converged to a point that violates the constraints by {violation:.3e}")
    } else {
        MAX_EVALUATIONS.to_string()
    };
    if options.disp {
        println!("COBYLA: {message} f = {:.10e}", search.best.f);
    }
    Ok(OptimizeResults {
        x: search.best.x,
        fun: search.best.f,
        constr: Some(search.best.c),
        nit: search.iterations,
        nfev: nlp.nfev,
        success,
        status: if success { 0 } else { 1 },
        message,
        ..OptimizeResults::default()
    })
}

fn largest(v: &Array1<f64>) -> f64 {
    v.iter().fold(0.0, |m: f64, v| m.max(v.abs()))
}

fn length(v: &Array1<f64>) -> f64 {
    v.dot(v).sqrt()
}

/// Inverse by elimination with pivots, if there is one
fn inverse(matrix: &Array2<f64>) -> Option<Array2<f64>> {
    let n = matrix.nrows();
    let mut a = matrix.clone();
    let mut inv = Array2::<f64>::eye(n);
    for k in 0..n {
        let pivot = (k..n).max_by(|&i, &j| a[[i, k]].abs().total_cmp(&a[[j, k]].abs()))?;
        let value = a[[pivot, k]];
        if value == 0.0 || !value.is_finite() {
            return None;
        }
        for j in 0..n {
            a.swap([k, j], [pivot, j]);
            inv.swap([k, j], [pivot, j]);
        }
        for j in 0..n {
            a[[k, j]] /= value;
            inv[[k, j]] /= value;
        }
        for i in 0..n {
            let factor = a[[i, k]];
            if i != k && factor != 0.0 {
                for j in 0..n {
                    a[[i, j]] -= factor * a[[k, j]];
                    inv[[i, j]] -= factor * inv[[k, j]];
                }
            }
        }
    }
    Some(inv)
}

/// Linear functions through the corners of a simplex
struct Linear {
    /// Edges from the best corner, in rows
    edges: Array2<f64>,
    inverse: Array2<f64>,
    gradient: Array1<f64>,
    /// Gradients of the constraints, in rows
    jacobian: Array2<f64>,
}

impl Linear {
    fn new(best: &Values, others: &[Values]) -> Option<Self> {
        let (n, m) = (best.x.len(), best.c.len());
        let edges = Array2::from_shape_fn((n, n), |(i, j)| others[i].x[j] - best.x[j]);
        let inverse = inverse(&edges)?;
        let df: Array1<f64> = others.iter().map(|o| o.f - best.f).collect();
        let dc = Array2::from_shape_fn((n, m), |(i, k)| others[i].c[k] - best.c[k]);
        Some(Linear {
            gradient: inverse.dot(&df),
            jacobian: inverse.dot(&dc).t().to_owned(),
            edges,
            inverse,
        })
    }
}

struct Search {
    best: Values,
    /// Price of the violation of a constraint
    penalty: f64,
    iterations: usize,
}

impl Search {
    fn merit(&self, at: &Values, nlp: &Nlp<'_>) -> f64 {
        let value = at.f + self.penalty * nlp.violations(&at.c).sum();
        if value.is_nan() {
            f64::INFINITY
        } else {
            value
        }
    }

    /// Search with a shrinking radius; `false` if the evaluations are used up before the end
    fn run(&mut self, nlp: &mut Nlp<'_>, first: f64, last: f64, max_points: usize) -> bool {
        let n = self.best.x.len();
        let mut radius = first;
        let mut others = self.simplex(nlp, radius);
        loop {
            self.iterations += 1;
            if nlp.nfev >= max_points {
                return false;
            }
            self.put_best_first(&mut others, nlp);
            let Some(linear) = Linear::new(&self.best, &others) else {
                others = self.simplex(nlp, radius);
                continue;
            };

            // Each corner has a distance from the face that is opposite to it.
            let heights: Vec<f64> = (0..n)
                .map(|i| 1.0 / length(&linear.inverse.column(i).to_owned()))
                .collect();
            let bad = (0..n).find(|&i| {
                length(&linear.edges.row(i).to_owned()) > 2.1 * radius || heights[i] < 0.2 * radius
            });

            let (step, hopeful) = self.step(nlp, &linear, radius);
            let mut good = false;
            if hopeful && largest(&step) >= 0.5 * radius {
                let before = self.merit(&self.best, nlp);
                let next = nlp.values(nlp.projected(&self.best.x + &step));
                let linear_c = &self.best.c + &linear.jacobian.dot(&step);
                let expected = before
                    - (self.best.f
                        + linear.gradient.dot(&step)
                        + self.penalty * nlp.violations(&linear_c).sum());
                let gained = before - self.merit(&next, nlp);
                good = gained > 0.1 * expected && gained > 0.0;
                // The corner that leaves is one that the new point can replace without making
                // the simplex flat, and a distant one rather than a near one.
                let weights = linear.inverse.t().dot(&step);
                let leaving = (0..n)
                    .map(|i| {
                        let away = length(&(&others[i].x - &next.x));
                        (i, weights[i].abs() * (away / radius).max(1.0))
                    })
                    .max_by(|a, b| a.1.total_cmp(&b.1));
                if let Some((i, weight)) = leaving {
                    if next.f.is_finite()
                        && next.c.iter().all(|v| v.is_finite())
                        && (gained > 0.0 || weight > 1.0)
                        && weight > 1e-3
                    {
                        others[i] = next;
                    } else if gained > 0.0 {
                        self.best = next;
                        others = self.simplex(nlp, radius);
                    }
                }
            }
            if good {
                continue;
            }
            // The step may have failed because the linear functions are bad, not because the
            // radius is too large.
            if let Some(i) = bad {
                let normal = linear.inverse.column(i).to_owned() * (heights[i] * 0.5 * radius);
                let downhill = linear.gradient.dot(&normal) <= 0.0;
                let sides = if downhill { [1.0, -1.0] } else { [-1.0, 1.0] };
                let mut found = None;
                for side in sides {
                    let x = nlp.projected(&self.best.x + &(&normal * side));
                    if length(&(&x - &self.best.x)) > 0.9 * 0.5 * radius {
                        found = Some(nlp.values(x));
                        break;
                    }
                }
                match found {
                    Some(corner) if corner.f.is_finite() => others[i] = corner,
                    _ => others = self.simplex(nlp, radius),
                }
                continue;
            }
            if radius <= last {
                self.put_best_first(&mut others, nlp);
                return true;
            }
            radius = if radius <= 3.0 * last {
                last
            } else {
                0.5 * radius
            };
        }
    }

    /// A simplex with edges along the axes
    fn simplex(&self, nlp: &mut Nlp<'_>, radius: f64) -> Vec<Values> {
        (0..self.best.x.len())
            .map(|i| {
                let (lower, upper) = nlp.limits(i);
                let at = self.best.x[i];
                let mut step = radius.min((upper - at).max(at - lower));
                if at + step > upper {
                    step = -step;
                }
                let mut corner = self.best.clone();
                for _ in 0..60 {
                    let mut x = self.best.x.clone();
                    x[i] = at + step;
                    corner = nlp.values(x);
                    if corner.f.is_finite() && corner.c.iter().all(|v| v.is_finite()) {
                        break;
                    }
                    step *= if step > 0.0 && at - step >= lower {
                        -1.0
                    } else {
                        0.5
                    };
                }
                corner
            })
            .collect()
    }

    fn put_best_first(&mut self, others: &mut [Values], nlp: &Nlp<'_>) {
        for other in others {
            if self.merit(other, nlp) < self.merit(&self.best, nlp) {
                std::mem::swap(other, &mut self.best);
            }
        }
    }

    /// Minimize the linear functions in the trust region; the second value tells whether they
    /// promise a decrease of the penalty function
    fn step(&mut self, nlp: &Nlp<'_>, linear: &Linear, radius: f64) -> (Array1<f64>, bool) {
        let n = self.best.x.len();
        let size = length(&linear.gradient).max(f64::MIN_POSITIVE);
        // In units of the radius. The small quadratic term makes the solution unique.
        let matrix = Array2::<f64>::eye(n) * 1e-4;
        let g = &linear.gradient / size;
        let mut rows: Vec<LinearRow> = nlp
            .rows
            .iter()
            .enumerate()
            .map(|(k, row)| {
                let normal = linear.jacobian.row(k).to_owned();
                let scale = length(&normal).max(f64::MIN_POSITIVE);
                LinearRow {
                    normal: normal / scale,
                    offset: self.best.c[k] / (scale * radius),
                    equality: row.equality,
                    soft: true,
                }
            })
            .collect();
        for i in 0..n {
            let (lower, upper) = nlp.limits(i);
            let room = (
                ((self.best.x[i] - lower) / radius).min(1.0),
                ((upper - self.best.x[i]) / radius).min(1.0),
            );
            for (room, side) in [(room.0, 1.0), (room.1, -1.0)] {
                let mut normal = Array1::zeros(n);
                normal[i] = side;
                rows.push(LinearRow {
                    normal,
                    offset: room,
                    equality: false,
                    soft: false,
                });
            }
        }
        let Ok(solution) = solve_elastic(&matrix, &g, &rows, 1e3) else {
            return (Array1::zeros(n), false);
        };
        let needed = (0..nlp.rows.len())
            .map(|k| {
                let scale = length(&linear.jacobian.row(k).to_owned()).max(f64::MIN_POSITIVE);
                solution.multipliers[k].abs() * size / scale
            })
            .filter(|v| v.is_finite())
            .fold(0.0, f64::max);
        if self.penalty < 1.5 * needed {
            self.penalty = 2.0 * needed;
        }
        let step = &solution.d * radius;
        let linear_c = &self.best.c + &linear.jacobian.dot(&step);
        let change = linear.gradient.dot(&step)
            + self.penalty * (nlp.violations(&linear_c).sum() - nlp.violations(&self.best.c).sum());
        (step, change < 0.0)
    }
}

// Implement error conversion for validation errors
impl From<scirs2_core::error::CoreError> for OptimizeError {
    fn from(error: scirs2_core::error::CoreError) -> Self {
        OptimizeError::ValueError(error.to_string())
    }
}
