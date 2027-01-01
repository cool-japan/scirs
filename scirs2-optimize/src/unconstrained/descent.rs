//! Common machinery of the gradient-based minimizers
//!
//! The methods differ in the direction that they propose ([`DirectionModel`]); the evaluation of
//! the function and its derivatives ([`Problem`]), the search along the direction, the treatment
//! of bounds and the decision when to stop are the same for all of them and are kept here.
//!
//! Bounds are treated as in projected Newton methods (Bertsekas, "Projected Newton methods for
//! optimization problems with simple constraints", SIAM J. Control Optim. 20, 1982): variables
//! that lie on a bound and whose gradient points out of the box are left out of the model, and
//! a step that crosses a bound is bent back onto it. The function is never evaluated outside the
//! box, not even for differences.

use crate::error::OptimizeError;
use crate::simd_ops::SimdVectorOps;
use crate::unconstrained::result::OptimizeResult;
use crate::unconstrained::{Bounds, Options};
use scirs2_core::ndarray::{Array1, Array2, ArrayView1};

/// Smallest relative step of a central first difference (third root of the precision)
const FIRST_DIFFERENCE_STEP: f64 = 6.055_454_452_393_343e-6;
/// Smallest relative step of a second difference (fourth root of the precision)
const SECOND_DIFFERENCE_STEP: f64 = 1.220_703_125e-4;

type Objective<'a> = &'a mut dyn FnMut(&ArrayView1<f64>) -> f64;
type Gradient<'a> = &'a dyn Fn(&ArrayView1<f64>) -> Array1<f64>;
type Hessian<'a> = &'a dyn Fn(&ArrayView1<f64>) -> Array2<f64>;

/// The function to be minimized with its derivatives, bounds and counters
pub(crate) struct Problem<'a> {
    fun: Objective<'a>,
    grad: Option<Gradient<'a>>,
    hess: Option<Hessian<'a>>,
    bounds: Option<&'a Bounds>,
    eps: f64,
    pub nfev: usize,
    pub ngev: usize,
    pub nhev: usize,
}

impl<'a> Problem<'a> {
    pub fn new(
        fun: Objective<'a>,
        grad: Option<Gradient<'a>>,
        hess: Option<Hessian<'a>>,
        bounds: Option<&'a Bounds>,
        eps: f64,
    ) -> Self {
        Problem {
            fun,
            grad,
            hess,
            bounds: bounds.filter(|b| b.has_bounds()),
            eps,
            nfev: 0,
            ngev: 0,
            nhev: 0,
        }
    }

    /// Check the bounds and put the start into the box
    pub fn start(&self, x0: Array1<f64>) -> Result<Array1<f64>, OptimizeError> {
        if x0.is_empty() {
            return Err(OptimizeError::ValueError(
                "Initial guess must have at least one element".to_string(),
            ));
        }
        if x0.iter().any(|v| !v.is_finite()) {
            return Err(OptimizeError::ValueError(
                "Initial guess must be finite".to_string(),
            ));
        }
        if let Some(b) = self.bounds {
            if b.lower.len() != x0.len() || b.upper.len() != x0.len() {
                return Err(OptimizeError::ValueError(format!(
                    "{} variables, but {} lower and {} upper bounds",
                    x0.len(),
                    b.lower.len(),
                    b.upper.len()
                )));
            }
            for i in 0..x0.len() {
                let (lower, upper) = self.limits(i);
                if !(lower <= upper) {
                    return Err(OptimizeError::ValueError(format!(
                        "Lower bound {lower} of variable {i} is not below its upper bound {upper}"
                    )));
                }
            }
        }
        Ok(self.projected(x0))
    }

    pub fn is_bounded(&self) -> bool {
        self.bounds.is_some()
    }

    /// The interval of variable `i`
    pub fn limits(&self, i: usize) -> (f64, f64) {
        match self.bounds {
            Some(b) => (
                b.lower[i].unwrap_or(f64::NEG_INFINITY),
                b.upper[i].unwrap_or(f64::INFINITY),
            ),
            None => (f64::NEG_INFINITY, f64::INFINITY),
        }
    }

    pub fn projected(&self, mut x: Array1<f64>) -> Array1<f64> {
        if self.bounds.is_some() {
            for i in 0..x.len() {
                let (lower, upper) = self.limits(i);
                x[i] = x[i].max(lower).min(upper);
            }
        }
        x
    }

    pub fn value(&mut self, x: &Array1<f64>) -> f64 {
        self.nfev += 1;
        (self.fun)(&x.view())
    }

    fn step_of(&self, x: f64, smallest: f64) -> f64 {
        self.eps.abs().max(smallest) * (1.0 + x.abs())
    }

    /// The gradient at `x`, where the function has the value `f`
    ///
    /// Differences have an error of the second order in the step also beside a bound, where
    /// both points have to lie on the same side.
    pub fn gradient(&mut self, x: &Array1<f64>, f: f64) -> Result<Array1<f64>, OptimizeError> {
        self.ngev += 1;
        if let Some(grad) = self.grad {
            let g = grad(&x.view());
            if g.len() != x.len() {
                return Err(OptimizeError::ValueError(format!(
                    "The gradient has {} elements for {} variables",
                    g.len(),
                    x.len()
                )));
            }
            if g.iter().any(|v| !v.is_finite()) {
                return Err(OptimizeError::ComputationError(
                    "The gradient is not finite".to_string(),
                ));
            }
            return Ok(g);
        }
        let mut g = Array1::zeros(x.len());
        let mut probe = x.clone();
        for i in 0..x.len() {
            let (lower, upper) = self.limits(i);
            let mut h = self.step_of(x[i], FIRST_DIFFERENCE_STEP);
            let (below, above) = (x[i] - lower, upper - x[i]);
            if below.max(above) <= 0.0 {
                continue; // the bounds leave this variable no choice
            }
            let mut at = |problem: &mut Self, value: f64| {
                probe[i] = value;
                let result = problem.value(&probe);
                probe[i] = x[i];
                result
            };
            g[i] = if below >= h && above >= h {
                let (up, down) = (x[i] + h, x[i] - h);
                (at(self, up) - at(self, down)) / (up - down)
            } else {
                let side = if above >= below { 1.0 } else { -1.0 };
                h = h.min(0.5 * below.max(above));
                let near = at(self, x[i] + side * h);
                let far = at(self, x[i] + side * 2.0 * h);
                side * (4.0 * near - 3.0 * f - far) / (2.0 * h)
            };
            if !g[i].is_finite() {
                return Err(OptimizeError::ComputationError(
                    "Function returned non-finite value during gradient computation".to_string(),
                ));
            }
        }
        Ok(g)
    }

    /// The Hessian at `x`, or, beside a bound, at a point one step inside
    pub fn hessian(&mut self, x: &Array1<f64>) -> Result<Array2<f64>, OptimizeError> {
        self.nhev += 1;
        let n = x.len();
        let mut hess = Array2::zeros((n, n));
        if let Some(exact) = self.hess {
            let given = exact(&x.view());
            if given.dim() != (n, n) {
                return Err(OptimizeError::ValueError(format!(
                    "The Hessian has the shape {:?} for {n} variables",
                    given.dim()
                )));
            }
            return Ok(given);
        }
        let mut centre = x.clone();
        let mut h = Array1::zeros(n);
        for i in 0..n {
            let (lower, upper) = self.limits(i);
            h[i] = self
                .step_of(x[i], SECOND_DIFFERENCE_STEP)
                .min(0.5 * (upper - lower));
            if h[i] > 0.0 {
                centre[i] = x[i].max(lower + h[i]).min(upper - h[i]);
            }
        }
        let f0 = self.value(&centre);
        for i in 0..n {
            if h[i] <= 0.0 {
                continue;
            }
            let mut p = centre.clone();
            p[i] = centre[i] + h[i];
            let up = self.value(&p);
            p[i] = centre[i] - h[i];
            let down = self.value(&p);
            hess[[i, i]] = (up - 2.0 * f0 + down) / (h[i] * h[i]);
            for j in 0..i {
                if h[j] <= 0.0 {
                    continue;
                }
                let mut sum = 0.0;
                for (si, sj) in [(1.0, 1.0), (1.0, -1.0), (-1.0, 1.0), (-1.0, -1.0)] {
                    p[i] = centre[i] + si * h[i];
                    p[j] = centre[j] + sj * h[j];
                    sum += si * sj * self.value(&p);
                }
                p[j] = centre[j];
                hess[[i, j]] = sum / (4.0 * h[i] * h[j]);
                hess[[j, i]] = hess[[i, j]];
            }
        }
        if hess.iter().any(|v| !v.is_finite()) {
            return Err(OptimizeError::ComputationError(
                "Function returned non-finite value during Hessian computation".to_string(),
            ));
        }
        Ok(hess)
    }

    /// The product of the Hessian with `v`, from differences of the gradient
    pub fn hessian_times(
        &mut self,
        x: &Array1<f64>,
        f: f64,
        g: &Array1<f64>,
        v: &Array1<f64>,
    ) -> Result<Array1<f64>, OptimizeError> {
        let length = v.dot(v).sqrt();
        if length == 0.0 {
            return Ok(Array1::zeros(x.len()));
        }
        // The error of a gradient that is itself a difference is about 1e-10.
        let smallest = if self.grad.is_some() {
            FIRST_DIFFERENCE_STEP
        } else {
            5e-4
        };
        let wanted = smallest * (1.0 + x.dot(x).sqrt()) / length;
        let reach = |sign: f64| {
            let mut reach = wanted;
            for i in 0..x.len() {
                let (lower, upper) = self.limits(i);
                let change = sign * v[i];
                if change > 0.0 {
                    reach = reach.min((upper - x[i]) / change);
                } else if change < 0.0 {
                    reach = reach.min((lower - x[i]) / change);
                }
            }
            reach.max(0.0)
        };
        let (ahead, behind) = (reach(1.0), reach(-1.0));
        if ahead + behind < 1e-3 * wanted {
            // `v` leaves the box on both sides. Its components do not, one by one.
            let mut sum = Array1::zeros(x.len());
            for i in 0..x.len() {
                let (lower, upper) = self.limits(i);
                if v[i] != 0.0 && upper > lower {
                    let mut unit = Array1::zeros(x.len());
                    unit[i] = v[i];
                    if x.len() == 1 || unit == *v {
                        return Err(OptimizeError::ComputationError(
                            "The box is too narrow for differences".to_string(),
                        ));
                    }
                    sum += &self.hessian_times(x, f, g, &unit)?;
                }
            }
            return Ok(sum);
        }
        let mut side = |problem: &mut Self, t: f64| -> Result<Array1<f64>, OptimizeError> {
            if t == 0.0 {
                return Ok(g.clone());
            }
            let y = problem.projected(x + &(v * t));
            let fy = if problem.grad.is_some() {
                f
            } else {
                problem.value(&y)
            };
            problem.gradient(&y, fy)
        };
        let up = side(self, ahead)?;
        let down = side(self, -behind)?;
        Ok((up - down) / (ahead + behind))
    }

    /// Which variables may move: not those on a bound with the gradient pointing outwards
    pub fn free(&self, x: &Array1<f64>, g: &Array1<f64>) -> Vec<bool> {
        (0..x.len())
            .map(|i| {
                let (lower, upper) = self.limits(i);
                !(lower >= upper
                    || (x[i] <= lower && g[i] >= 0.0)
                    || (x[i] >= upper && g[i] <= 0.0))
            })
            .collect()
    }
}

pub(crate) fn masked(v: &Array1<f64>, free: &[bool]) -> Array1<f64> {
    v.iter()
        .zip(free)
        .map(|(&value, &free)| if free { value } else { 0.0 })
        .collect()
}

pub(crate) fn norm(v: &Array1<f64>) -> f64 {
    v.dot(v).sqrt()
}

/// When to stop
#[derive(Debug, Clone)]
pub(crate) struct Stopping {
    pub gtol: f64,
    pub ftol: f64,
    pub xtol: f64,
    pub max_iter: usize,
    pub max_fev: Option<usize>,
}

impl Stopping {
    pub fn from_options(options: &Options) -> Self {
        Stopping {
            gtol: options.gtol,
            ftol: options.ftol,
            xtol: options.xtol,
            max_iter: options.max_iter,
            max_fev: options.max_fev,
        }
    }

    /// Neither the value nor the point changes any more
    ///
    /// A small change of the value alone is no sign of a minimum: it is small on every step
    /// along a curved valley.
    pub fn stalled(&self, change: f64, f: f64, step: f64, x: &Array1<f64>) -> bool {
        change.abs() <= self.ftol * (1.0 + f.abs()) && step <= self.xtol * (1.0 + norm(x))
    }

    pub fn out_of_evaluations(&self, nfev: usize) -> bool {
        self.max_fev.is_some_and(|limit| nfev >= limit)
    }
}

/// How a minimization ended
#[derive(Debug, Clone)]
pub(crate) struct Outcome {
    pub x: Array1<f64>,
    pub f: f64,
    pub g: Array1<f64>,
    pub nit: usize,
    pub success: bool,
    pub message: String,
}

impl Outcome {
    /// Give the value in the type of the caller's function
    pub fn into_result<S>(self, fun: S, nfev: usize) -> OptimizeResult<S> {
        OptimizeResult {
            x: self.x,
            fun,
            nit: self.nit,
            func_evals: nfev,
            nfev,
            success: self.success,
            message: self.message,
            jacobian: Some(self.g),
            hessian: None,
        }
    }
}

pub(crate) const CONVERGED: &str = "Optimization terminated successfully.";
pub(crate) const MAX_ITERATIONS: &str = "Maximum iterations reached.";
pub(crate) const MAX_EVALUATIONS: &str = "Maximum number of function evaluations reached.";

/// Whether a decrease of this size is lost in the rounding errors of the function
pub(crate) fn below_rounding(decrease: f64, f: f64) -> bool {
    decrease.abs() <= 64.0 * f64::EPSILON * f.abs().max(f64::MIN_POSITIVE)
}

/// A proposed direction
pub(crate) struct Direction {
    pub d: Array1<f64>,
    /// Whether the full step is a good first guess, as for Newton's method
    pub scaled: bool,
}

/// What distinguishes the methods: how the next direction is found
pub(crate) trait DirectionModel {
    /// A direction for the free variables; the others have to be zero
    fn direction(
        &mut self,
        problem: &mut Problem<'_>,
        x: &Array1<f64>,
        f: f64,
        g: &Array1<f64>,
        free: &[bool],
    ) -> Result<Direction, OptimizeError>;

    /// Learn from a step and the change of the gradient
    fn update(&mut self, s: &Array1<f64>, y: &Array1<f64>);

    /// Forget everything, because the last direction was of no use
    fn reset(&mut self);

    /// How exact the search along the direction has to be
    fn search(&self) -> Search {
        Search::default()
    }
}

/// Parameters of the search along a direction
#[derive(Debug, Clone, Copy)]
pub(crate) struct Search {
    /// Required part of the decrease that the slope promises
    pub decrease: f64,
    /// Part of the slope that may remain (between `decrease` and 1)
    pub curvature: f64,
    pub max_steps: usize,
}

impl Default for Search {
    fn default() -> Self {
        Search {
            decrease: 1e-4,
            curvature: 0.9,
            max_steps: 60,
        }
    }
}

struct Point {
    x: Array1<f64>,
    f: f64,
    g: Array1<f64>,
}

/// Find a step with the strong Wolfe conditions (Nocedal & Wright, "Numerical Optimization",
/// 2nd ed., section 3.5), or at least one with a sufficient decrease
///
/// Where the decrease is lost in rounding errors, it is judged by the slope (Hager & Zhang,
/// SIAM J. Optim. 16, 2005, "approximate Wolfe conditions").
fn wolfe_search(
    problem: &mut Problem<'_>,
    start: &Point,
    d: &Array1<f64>,
    first: f64,
    longest: f64,
    search: Search,
) -> Result<Option<Point>, OptimizeError> {
    let slope0 = start.g.dot(d);
    let noise = 8.0 * f64::EPSILON * start.f.abs();
    let mut low = (0.0, start.f, slope0);
    let mut best: Option<Point> = None;
    let mut high: Option<(f64, f64, Option<f64>)> = None;
    let mut alpha = first.min(longest);

    for _ in 0..search.max_steps {
        let x = problem.projected(&start.x + &(d * alpha));
        if x == start.x {
            break;
        }
        let f = problem.value(&x);
        let enough = f <= start.f + search.decrease * alpha * slope0;
        let in_the_noise = f <= start.f + noise && -alpha * slope0 <= 16.0 * noise;
        if !f.is_finite() || !(enough || in_the_noise) || (f > low.1 + noise && low.0 > 0.0) {
            high = Some((alpha, f, None));
        } else {
            let g = problem.gradient(&x, f)?;
            let slope = g.dot(d);
            let done = slope.abs() <= -search.curvature * slope0;
            if enough || done {
                best = Some(Point { x, f, g });
            }
            if done || (alpha >= longest && slope < 0.0) {
                return Ok(best);
            }
            let ahead = high.map_or(1.0, |h| h.0 - alpha);
            if slope * ahead >= 0.0 {
                high = Some((low.0, low.1, Some(low.2)));
            }
            low = (alpha, f, slope);
        }
        alpha = match high {
            None => (4.0 * alpha).min(longest),
            Some((end, f_end, slope_end)) => {
                let width = end - low.0;
                if width.abs() <= 1e-15 * low.0.abs().max(end.abs()) {
                    break;
                }
                let guess = if !f_end.is_finite() {
                    0.1
                } else {
                    interpolate(low.1, low.2 * width, f_end, slope_end.map(|s| s * width))
                };
                low.0 + width * guess.clamp(0.05, 0.95)
            }
        };
    }
    Ok(best)
}

/// Minimum in (0, 1) of the polynomial with the given values and slopes at 0 and 1
fn interpolate(f0: f64, slope0: f64, f1: f64, slope1: Option<f64>) -> f64 {
    let guess = match slope1 {
        Some(slope1) => {
            let a = slope0 + slope1 - 3.0 * (f1 - f0);
            let root = a * a - slope0 * slope1;
            if root < 0.0 {
                return 0.5;
            }
            // Written so that nothing cancels for a cubic that is nearly a parabola.
            let root = root.sqrt();
            1.0 - (slope1 + root - a) / (slope1 - slope0 + 2.0 * root)
        }
        None => -0.5 * slope0 / (f1 - f0 - slope0),
    };
    if guess.is_finite() {
        guess
    } else {
        0.5
    }
}

/// The step along the path that follows the bounds once it has met them
fn bent_search(
    problem: &mut Problem<'_>,
    start: &Point,
    d: &Array1<f64>,
    first: f64,
    first_bound: f64,
    search: Search,
) -> Result<Option<Point>, OptimizeError> {
    let mut alpha = first;
    while alpha > first_bound {
        let x = problem.projected(&start.x + &(d * alpha));
        let expected = start.g.dot(&(&x - &start.x));
        if expected < 0.0 {
            let f = problem.value(&x);
            if f <= start.f + search.decrease * expected {
                let g = problem.gradient(&x, f)?;
                return Ok(Some(Point { x, f, g }));
            }
        }
        alpha *= 0.5;
        if alpha <= first_bound || alpha < 1e-12 * first {
            break;
        }
    }
    Ok(None)
}

/// The largest multiple of `d` that stays in the box
pub(crate) fn distance_to_bounds(problem: &Problem<'_>, x: &Array1<f64>, d: &Array1<f64>) -> f64 {
    let mut distance = f64::INFINITY;
    if problem.is_bounded() {
        for i in 0..x.len() {
            let (lower, upper) = problem.limits(i);
            if d[i] > 0.0 {
                distance = distance.min((upper - x[i]) / d[i]);
            } else if d[i] < 0.0 {
                distance = distance.min((lower - x[i]) / d[i]);
            }
        }
    }
    distance.max(0.0)
}

/// Minimize by searches along the directions of `model`
pub(crate) fn minimize_by_descent(
    problem: &mut Problem<'_>,
    x0: Array1<f64>,
    stopping: &Stopping,
    initial_step: Option<f64>,
    max_step: Option<f64>,
    model: &mut dyn DirectionModel,
) -> Result<Outcome, OptimizeError> {
    let x = problem.start(x0)?;
    let f = problem.value(&x);
    if !f.is_finite() {
        return Err(OptimizeError::ComputationError(
            "Initial function value is not finite".to_string(),
        ));
    }
    let g = problem.gradient(&x, f)?;
    let mut now = Point { x, f, g };
    let mut fresh = true;
    let mut along_gradient = false;
    let mut stalls = 0;
    let mut last_decrease = f64::INFINITY;
    let mut nit = 0;

    let (success, message) = loop {
        let free = problem.free(&now.x, &now.g);
        let g = masked(&now.g, &free);
        if norm(&g) <= stopping.gtol {
            break (true, CONVERGED.to_string());
        }
        if nit >= stopping.max_iter {
            break (false, MAX_ITERATIONS.to_string());
        }
        if stopping.out_of_evaluations(problem.nfev) {
            break (false, MAX_EVALUATIONS.to_string());
        }

        let mut proposal = if along_gradient {
            Direction {
                d: -&g,
                scaled: false,
            }
        } else {
            model.direction(problem, &now.x, now.f, &g, &free)?
        };
        for i in 0..g.len() {
            let (lower, upper) = problem.limits(i);
            let outwards = (now.x[i] <= lower && proposal.d[i] < 0.0)
                || (now.x[i] >= upper && proposal.d[i] > 0.0);
            if outwards || !free[i] {
                proposal.d[i] = 0.0;
            }
        }
        let slope = g.dot(&proposal.d);
        if !(slope < -1e-12 * norm(&g) * norm(&proposal.d)) {
            model.reset();
            fresh = true;
            along_gradient = true;
            proposal = Direction {
                d: -&g,
                scaled: false,
            };
        }
        let d = proposal.d;
        let slope = now.g.dot(&d);
        let length = norm(&d);

        let mut first = if proposal.scaled {
            1.0
        } else if let (0, Some(step)) = (nit, initial_step) {
            step / length
        } else if last_decrease.is_finite() && !fresh {
            // As if the decrease of the last step would be repeated.
            (-2.02 * last_decrease / slope).max(f64::MIN_POSITIVE)
        } else {
            1f64.min(1.0 / length)
        };
        let mut longest = max_step.map_or(f64::INFINITY, |step| step / length);
        first = first.min(longest);

        let first_bound = distance_to_bounds(problem, &now.x, &d);
        let mut found = None;
        if first_bound < first {
            found = bent_search(problem, &now, &d, first, first_bound, model.search())?;
        }
        if found.is_none() {
            longest = longest.min(first_bound);
            found = wolfe_search(problem, &now, &d, first, longest, model.search())?;
        }

        let Some(next) = found else {
            // The decrease that a scaled direction promises is half of the slope.
            if proposal.scaled && below_rounding(slope, now.f) {
                break (true, CONVERGED.to_string());
            }
            if along_gradient {
                break (
                    false,
                    format!(
                        "No decrease along the gradient, whose norm is {:.3e}: precision loss or \
                         a wrong gradient",
                        norm(&g)
                    ),
                );
            }
            model.reset();
            fresh = true;
            along_gradient = true;
            continue;
        };

        nit += 1;
        let s = &next.x - &now.x;
        let y = &next.g - &now.g;
        model.update(&s, &y);
        fresh = false;
        along_gradient = false;
        last_decrease = (now.f - next.f).max(0.0);
        let step = norm(&s);
        if stopping.stalled(now.f - next.f, next.f, step, &next.x) {
            stalls += 1;
        } else {
            stalls = 0;
        }
        now = next;
        if stalls >= 3 {
            break (true, CONVERGED.to_string());
        }
    };

    Ok(Outcome {
        x: now.x,
        f: now.f,
        g: now.g,
        nit,
        success,
        message,
    })
}

/// Cholesky factor of the free part of `matrix` + `shift` · identity
fn factor(matrix: &Array2<f64>, index: &[usize], shift: f64) -> Option<Array2<f64>> {
    let m = index.len();
    let mut l = Array2::<f64>::zeros((m, m));
    for i in 0..m {
        for j in 0..=i {
            let mut sum = matrix[[index[i], index[j]]];
            if i == j {
                sum += shift;
            }
            for k in 0..j {
                sum -= l[[i, k]] * l[[j, k]];
            }
            if i == j {
                let scale = matrix[[index[i], index[i]]].abs() + shift;
                if !(sum > 1e-14 * scale) {
                    return None;
                }
                l[[i, i]] = sum.sqrt();
            } else {
                l[[i, j]] = sum / l[[j, j]];
            }
        }
    }
    Some(l)
}

/// Solve `matrix · d = -g` for the free variables, with a multiple of the identity added if the
/// matrix is not positive definite
pub(crate) fn shifted_newton_direction(
    matrix: &Array2<f64>,
    g: &Array1<f64>,
    free: &[bool],
    smallest_shift: f64,
) -> Array1<f64> {
    let index: Vec<usize> = (0..g.len()).filter(|&i| free[i]).collect();
    let scale = index
        .iter()
        .flat_map(|&i| index.iter().map(move |&j| matrix[[i, j]].abs()))
        .fold(0.0, f64::max);
    let mut shift = 0.0;
    for _ in 0..60 {
        if let Some(l) = factor(matrix, &index, shift) {
            let m = index.len();
            let mut z = vec![0.0; m];
            for i in 0..m {
                let sum: f64 = (0..i).map(|k| l[[i, k]] * z[k]).sum();
                z[i] = (-g[index[i]] - sum) / l[[i, i]];
            }
            for i in (0..m).rev() {
                let sum: f64 = (i + 1..m).map(|k| l[[k, i]] * z[k]).sum();
                z[i] = (z[i] - sum) / l[[i, i]];
            }
            let mut d = Array1::zeros(g.len());
            for (&i, &value) in index.iter().zip(&z) {
                d[i] = value;
            }
            return d;
        }
        shift = if shift == 0.0 {
            smallest_shift.max(1e-6 * scale.max(f64::MIN_POSITIVE))
        } else {
            4.0 * shift
        };
        if !shift.is_finite() {
            break;
        }
    }
    masked(&-g, free)
}

/// How the approximation of the Hessian is corrected after a step
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum Correction {
    Bfgs,
    Dfp,
    Sr1,
}

/// Quasi-Newton methods with a full matrix
///
/// The Hessian is approximated and not its inverse, because the model of the free variables is
/// a part of the former only.
///
/// For BFGS the inverse is kept as well: while all variables are free, it saves the
/// factorization.
pub(crate) struct QuasiNewton {
    correction: Correction,
    b: Option<Array2<f64>>,
    inverse: Option<Array2<f64>>,
    simd: Option<SimdVectorOps>,
}

impl QuasiNewton {
    pub fn new(correction: Correction) -> Self {
        QuasiNewton {
            correction,
            b: None,
            inverse: None,
            simd: None,
        }
    }

    pub fn with_simd(mut self, simd: SimdVectorOps) -> Self {
        self.simd = Some(simd);
        self
    }

    fn times(&self, matrix: &Array2<f64>, vector: &Array1<f64>) -> Array1<f64> {
        match &self.simd {
            Some(simd) => simd.matvec(&matrix.view(), &vector.view()),
            None => matrix.dot(vector),
        }
    }

    /// `(I - s yᵀ/sy) H (I - y sᵀ/sy) + s sᵀ/sy`
    fn update_inverse(&mut self, s: &Array1<f64>, y: &Array1<f64>, sy: f64) {
        let Some(mut h) = self.inverse.take() else {
            return;
        };
        let hy = self.times(&h, y);
        let factor = (1.0 + y.dot(&hy) / sy) / sy;
        for i in 0..s.len() {
            for j in 0..s.len() {
                h[[i, j]] += factor * s[i] * s[j] - (hy[i] * s[j] + s[i] * hy[j]) / sy;
            }
        }
        if h.iter().all(|v| v.is_finite()) {
            self.inverse = Some(h);
        }
    }
}

impl DirectionModel for QuasiNewton {
    fn direction(
        &mut self,
        _problem: &mut Problem<'_>,
        _x: &Array1<f64>,
        _f: f64,
        g: &Array1<f64>,
        free: &[bool],
    ) -> Result<Direction, OptimizeError> {
        if let Some(h) = self.inverse.as_ref().filter(|_| free.iter().all(|&f| f)) {
            return Ok(Direction {
                d: -self.times(h, g),
                scaled: true,
            });
        }
        Ok(match &self.b {
            Some(b) => Direction {
                d: shifted_newton_direction(b, g, free, 0.0),
                scaled: true,
            },
            None => Direction {
                d: -g,
                scaled: false,
            },
        })
    }

    fn update(&mut self, s: &Array1<f64>, y: &Array1<f64>) {
        let n = s.len();
        let sy = s.dot(y);
        let positive = sy > 1e-10 * norm(s) * norm(y);
        if !positive && self.correction != Correction::Sr1 {
            return;
        }
        if self.b.is_none() {
            let scale = if positive { y.dot(y) / sy } else { 1.0 };
            self.b = Some(Array2::eye(n) * scale);
            if self.correction == Correction::Bfgs {
                self.inverse = Some(Array2::eye(n) / scale);
            }
        }
        self.update_inverse(s, y, sy);
        let Some(b) = self.b.as_mut() else {
            return;
        };
        let bs = b.dot(s);
        let sbs = s.dot(&bs);
        match self.correction {
            Correction::Bfgs => {
                if sbs <= 0.0 {
                    return;
                }
                for i in 0..n {
                    for j in 0..n {
                        b[[i, j]] += y[i] * y[j] / sy - bs[i] * bs[j] / sbs;
                    }
                }
            }
            Correction::Dfp => {
                let factor = (1.0 + sbs / sy) / sy;
                for i in 0..n {
                    for j in 0..n {
                        b[[i, j]] += factor * y[i] * y[j] - (y[i] * bs[j] + bs[i] * y[j]) / sy;
                    }
                }
            }
            Correction::Sr1 => {
                let r = y - &bs;
                let rs = r.dot(s);
                if rs.abs() > 1e-8 * norm(&r) * norm(s) {
                    for i in 0..n {
                        for j in 0..n {
                            b[[i, j]] += r[i] * r[j] / rs;
                        }
                    }
                }
            }
        }
        if b.iter().any(|v| !v.is_finite()) {
            self.reset();
        }
    }

    fn reset(&mut self) {
        self.b = None;
        self.inverse = None;
    }

    fn search(&self) -> Search {
        Search {
            // DFP recovers badly from an inexact search.
            curvature: if self.correction == Correction::Dfp {
                0.1
            } else {
                0.9
            },
            ..Search::default()
        }
    }
}

/// Hook for the computation of an L-BFGS direction on another device
pub(crate) type TwoLoopHook<'a> =
    &'a dyn Fn(&[Array1<f64>], &[Array1<f64>], &[f64], &Array1<f64>) -> Option<Array1<f64>>;

/// Limited-memory BFGS
pub(crate) struct LimitedMemory<'a> {
    memory: usize,
    s: Vec<Array1<f64>>,
    y: Vec<Array1<f64>>,
    rho: Vec<f64>,
    hook: Option<TwoLoopHook<'a>>,
    search: Search,
}

impl<'a> LimitedMemory<'a> {
    pub fn new(memory: usize, hook: Option<TwoLoopHook<'a>>) -> Self {
        LimitedMemory {
            memory: memory.max(1),
            s: Vec::new(),
            y: Vec::new(),
            rho: Vec::new(),
            hook,
            search: Search::default(),
        }
    }

    pub fn with_search(mut self, search: Search) -> Self {
        self.search = search;
        self
    }
}

impl DirectionModel for LimitedMemory<'_> {
    fn direction(
        &mut self,
        _problem: &mut Problem<'_>,
        _x: &Array1<f64>,
        _f: f64,
        g: &Array1<f64>,
        free: &[bool],
    ) -> Result<Direction, OptimizeError> {
        let all_free = free.iter().all(|&f| f);
        if all_free && !self.s.is_empty() {
            if let Some(d) = self
                .hook
                .and_then(|hook| hook(&self.s, &self.y, &self.rho, g))
            {
                return Ok(Direction { d, scaled: true });
            }
        }
        let mut q = -g;
        let mut scaled = false;
        let mut used = Vec::with_capacity(self.s.len());
        for (s, y) in self.s.iter().zip(&self.y).rev() {
            // With bounds the pairs are cut down to the free variables, whose part of the
            // Hessian they still describe.
            let (s, y) = if all_free {
                (s.clone(), y.clone())
            } else {
                (masked(s, free), masked(y, free))
            };
            let sy = s.dot(&y);
            if !(sy > 1e-10 * norm(&s) * norm(&y)) {
                continue;
            }
            let a = s.dot(&q) / sy;
            q.scaled_add(-a, &y);
            used.push((s, y, sy, a));
        }
        if let Some((_, y, sy, _)) = used.first() {
            q *= sy / y.dot(y);
            scaled = true;
        }
        for (s, y, sy, a) in used.iter().rev() {
            let b = y.dot(&q) / sy;
            q.scaled_add(a - b, s);
        }
        Ok(Direction { d: q, scaled })
    }

    fn update(&mut self, s: &Array1<f64>, y: &Array1<f64>) {
        let sy = s.dot(y);
        if sy > 1e-10 * norm(s) * norm(y) {
            if self.s.len() == self.memory {
                self.s.remove(0);
                self.y.remove(0);
                self.rho.remove(0);
            }
            self.s.push(s.clone());
            self.y.push(y.clone());
            self.rho.push(1.0 / sy);
        }
    }

    fn reset(&mut self) {
        self.s.clear();
        self.y.clear();
        self.rho.clear();
    }

    fn search(&self) -> Search {
        self.search
    }
}

/// Hook for the computation of a conjugate direction on another device
pub(crate) type ConjugateHook<'a> =
    &'a dyn Fn(&Array1<f64>, &Array1<f64>, &Array1<f64>) -> Option<Array1<f64>>;

/// Nonlinear conjugate gradients with the formula of Polak and Ribière, cut off at zero
pub(crate) struct ConjugateDirections<'a> {
    last: Option<(Array1<f64>, Array1<f64>, Vec<bool>)>,
    hook: Option<ConjugateHook<'a>>,
}

impl<'a> ConjugateDirections<'a> {
    pub fn new(hook: Option<ConjugateHook<'a>>) -> Self {
        ConjugateDirections { last: None, hook }
    }
}

impl DirectionModel for ConjugateDirections<'_> {
    fn direction(
        &mut self,
        _problem: &mut Problem<'_>,
        _x: &Array1<f64>,
        _f: f64,
        g: &Array1<f64>,
        free: &[bool],
    ) -> Result<Direction, OptimizeError> {
        let mut d = -g;
        if let Some((g_old, d_old, free_old)) = &self.last {
            if free_old == free {
                if let Some(done) = self.hook.and_then(|hook| hook(g_old, g, d_old)) {
                    d = done;
                } else {
                    let beta = (g.dot(g) - g.dot(g_old)) / g_old.dot(g_old);
                    if beta > 0.0 && beta.is_finite() {
                        d.scaled_add(beta, d_old);
                    }
                }
                if g.dot(&d) >= -1e-3 * g.dot(g) {
                    d = -g;
                }
            }
        }
        self.last = Some((g.clone(), d.clone(), free.to_vec()));
        Ok(Direction { d, scaled: false })
    }

    fn update(&mut self, _s: &Array1<f64>, _y: &Array1<f64>) {}

    fn reset(&mut self) {
        self.last = None;
    }

    fn search(&self) -> Search {
        Search {
            curvature: 0.1,
            ..Search::default()
        }
    }
}

/// Solve `H d = -g` approximately by conjugate gradients, up to a direction of negative
/// curvature (Nocedal & Wright, algorithm 7.1)
pub(crate) fn truncated_solve(
    g: &Array1<f64>,
    tolerance: f64,
    max_iter: usize,
    mut apply: impl FnMut(&Array1<f64>) -> Result<Array1<f64>, OptimizeError>,
    mut precondition: impl FnMut(&Array1<f64>) -> Array1<f64>,
) -> Result<Array1<f64>, OptimizeError> {
    let mut d = Array1::zeros(g.len());
    let mut r = -g;
    let mut z = precondition(&r);
    let mut p = z.clone();
    let mut rz = r.dot(&z);
    for iteration in 0..max_iter {
        let hp = apply(&p)?;
        let curvature = p.dot(&hp);
        if !(curvature > 1e-14 * norm(&p) * norm(&hp)) || !(rz > 0.0) {
            if iteration == 0 {
                let size = rz.abs() / curvature.abs();
                return Ok(if size.is_finite() && size > 0.0 && rz > 0.0 {
                    &p * size
                } else {
                    -g
                });
            }
            break;
        }
        let a = rz / curvature;
        d.scaled_add(a, &p);
        r.scaled_add(-a, &hp);
        if norm(&r) <= tolerance {
            break;
        }
        z = precondition(&r);
        let next = r.dot(&z);
        p = &z + &(&p * (next / rz));
        rz = next;
    }
    Ok(d)
}

/// The accuracy to which Newton's equations are solved: fast convergence near the minimum, not
/// much work far from it
pub(crate) fn forcing(g: &Array1<f64>) -> f64 {
    let g = norm(g);
    g * 0.1f64.min(g.sqrt()).max(1e-10)
}
