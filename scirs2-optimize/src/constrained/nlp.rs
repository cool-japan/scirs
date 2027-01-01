//! Sequential quadratic programming, the common core of SLSQP, SQP and the trust-region method
//!
//! In each iteration a quadratic model of the Lagrangian is minimized subject to the linearized
//! constraints. The step is judged by the exact penalty function `f + ν · violation` (Fletcher,
//! "Practical Methods of Optimization", 2nd ed., chapter 12; Nocedal & Wright, "Numerical
//! Optimization", 2nd ed., chapter 18), either along a line or with a trust region.

use super::qp_core::{cholesky, solve_elastic, solve_qp, LinearRow, QpFailure, QpSolution};
use crate::constrained::{Constraint, ConstraintKind, Options};
use crate::error::OptimizeError;
use crate::result::OptimizeResults;
use crate::unconstrained::descent;
use crate::unconstrained::Bounds;
use scirs2_core::ndarray::{Array1, Array2, ArrayView1};

pub(crate) type Function<'a> = &'a dyn Fn(&[f64]) -> f64;
pub(crate) type VectorFunction<'a> = &'a dyn Fn(&[f64]) -> Array1<f64>;
pub(crate) type MatrixFunction<'a> = &'a dyn Fn(&[f64]) -> Array2<f64>;

/// One constraint function `fun(x) >= 0`, or `= 0`
pub(crate) struct Row<'a> {
    pub fun: Function<'a>,
    pub jac: Option<VectorFunction<'a>>,
    pub equality: bool,
}

/// A nonlinear program
pub(crate) struct Nlp<'a> {
    n: usize,
    fun: Function<'a>,
    grad: Option<VectorFunction<'a>>,
    hess: Option<MatrixFunction<'a>>,
    pub rows: Vec<Row<'a>>,
    bounds: Bounds,
    eps: f64,
    pub nfev: usize,
    pub ngev: usize,
}

/// The values at a point
#[derive(Debug, Clone)]
pub(crate) struct Values {
    pub x: Array1<f64>,
    pub f: f64,
    pub c: Array1<f64>,
}

/// The derivatives at a point
#[derive(Debug, Clone)]
struct Slopes {
    g: Array1<f64>,
    a: Array2<f64>,
}

/// The bounds that a list of constraints contains
///
/// A box constraint does not tell to which variable it belongs. It holds for all of them; with
/// several of them there is no way to know what is meant.
pub(crate) fn box_of(constraints: &[Constraint], n: usize) -> Result<Bounds, OptimizeError> {
    let mut boxes = constraints.iter().filter(|c| c.is_bounds());
    let (lb, ub) = boxes.next().map_or((None, None), |c| (c.lb, c.ub));
    if boxes.next().is_some() {
        return Err(OptimizeError::ValueError(
            "Only one box constraint can be given, because it holds for all variables; write \
             bounds of single variables as inequalities"
                .to_string(),
        ));
    }
    if let (Some(lb), Some(ub)) = (lb, ub) {
        if !(lb <= ub) {
            return Err(OptimizeError::ValueError(format!(
                "The lower bound {lb} is not below the upper bound {ub}"
            )));
        }
    }
    Ok(Bounds {
        lower: vec![lb; n],
        upper: vec![ub; n],
    })
}

/// The constraints that are not bounds
pub(crate) fn rows_of(constraints: &[Constraint]) -> Vec<Row<'_>> {
    constraints
        .iter()
        .filter(|c| !c.is_bounds())
        .map(|c| Row {
            fun: &*c.fun,
            jac: c
                .jac
                .as_ref()
                .map(|jac| &**jac as &dyn Fn(&[f64]) -> Array1<f64>),
            equality: c.kind == ConstraintKind::Equality,
        })
        .collect()
}

/// A program whose inequalities are written as `g(x) <= 0`
pub(crate) struct Program<'a> {
    pub fun: Function<'a>,
    pub grad: Option<VectorFunction<'a>>,
    pub equalities: Vec<Function<'a>>,
    pub inequalities: Vec<Function<'a>>,
    pub bounds: Option<Bounds>,
    pub eps: f64,
}

/// The minimum of a [`Program`]
///
/// At the minimum, the gradients of the constraints times the multipliers add up to the negative
/// gradient of the objective.
pub(crate) struct Solved {
    pub outcome: NlpOutcome,
    pub equalities: Vec<f64>,
    pub inequalities: Vec<f64>,
    pub nfev: usize,
    pub ngev: usize,
}

impl Program<'_> {
    pub fn minimize(&self, x0: &[f64], settings: &SqpSettings) -> Result<Solved, OptimizeError> {
        let n = x0.len();
        if n == 0 {
            return Err(OptimizeError::InvalidInput(
                "The initial point must be non-empty".to_string(),
            ));
        }
        let negated: Vec<_> = self
            .inequalities
            .iter()
            .map(|g| move |x: &[f64]| -g(x))
            .collect();
        let row = |fun, equality| Row {
            fun,
            jac: None,
            equality,
        };
        let rows = self
            .equalities
            .iter()
            .map(|h| row(*h, true))
            .chain(negated.iter().map(|g| row(g as Function<'_>, false)))
            .collect();
        let bounds = self.bounds.clone().unwrap_or(Bounds {
            lower: vec![None; n],
            upper: vec![None; n],
        });
        let mut nlp = Nlp::new(n, self.fun, self.grad, None, rows, bounds, self.eps);
        let outcome = minimize_nlp(&mut nlp, x0, settings)?;
        let m = self.equalities.len();
        Ok(Solved {
            equalities: outcome.multipliers.iter().take(m).map(|v| -v).collect(),
            inequalities: outcome.multipliers.iter().skip(m).copied().collect(),
            outcome,
            nfev: nlp.nfev,
            ngev: nlp.ngev,
        })
    }
}

/// The values of the constraints that are not bounds
pub(crate) fn constraint_values(constraints: &[Constraint], x: &Array1<f64>) -> Array1<f64> {
    let x = x.to_vec();
    rows_of(constraints)
        .iter()
        .map(|row| (row.fun)(&x))
        .collect()
}

impl<'a> Nlp<'a> {
    pub fn new(
        n: usize,
        fun: Function<'a>,
        grad: Option<VectorFunction<'a>>,
        hess: Option<MatrixFunction<'a>>,
        rows: Vec<Row<'a>>,
        bounds: Bounds,
        eps: f64,
    ) -> Self {
        Nlp {
            n,
            fun,
            grad,
            hess,
            rows,
            bounds,
            eps,
            nfev: 0,
            ngev: 0,
        }
    }

    pub fn start(&self, x0: &[f64]) -> Result<Array1<f64>, OptimizeError> {
        let mut unused = |_: &ArrayView1<f64>| 0.0;
        descent::Problem::new(&mut unused, None, None, Some(&self.bounds), 0.0)
            .start(Array1::from(x0.to_vec()))
    }

    pub fn limits(&self, i: usize) -> (f64, f64) {
        (
            self.bounds.lower[i].unwrap_or(f64::NEG_INFINITY),
            self.bounds.upper[i].unwrap_or(f64::INFINITY),
        )
    }

    /// Cut off what rounding errors add to a step that ends on a bound
    pub fn projected(&self, mut x: Array1<f64>) -> Array1<f64> {
        for i in 0..self.n {
            let (lower, upper) = self.limits(i);
            x[i] = x[i].max(lower).min(upper);
        }
        x
    }

    pub fn values(&mut self, x: Array1<f64>) -> Values {
        self.nfev += 1;
        let at = x.to_vec();
        Values {
            f: (self.fun)(&at),
            c: self.rows.iter().map(|row| (row.fun)(&at)).collect(),
            x,
        }
    }

    fn derivative(
        &mut self,
        fun: Function<'a>,
        grad: Option<VectorFunction<'a>>,
        x: &Array1<f64>,
        value: f64,
        is_objective: bool,
    ) -> Result<Array1<f64>, OptimizeError> {
        let mut of_view = |x: &ArrayView1<f64>| fun(&x.to_vec());
        let given = grad.map(|grad| move |x: &ArrayView1<f64>| grad(&x.to_vec()));
        let given = given
            .as_ref()
            .map(|g| g as &dyn Fn(&ArrayView1<f64>) -> Array1<f64>);
        let mut problem =
            descent::Problem::new(&mut of_view, given, None, Some(&self.bounds), self.eps);
        let g = problem.gradient(x, value)?;
        if is_objective {
            self.nfev += problem.nfev;
            self.ngev += 1;
        }
        Ok(g)
    }

    fn slopes(&mut self, at: &Values) -> Result<Slopes, OptimizeError> {
        let g = self.derivative(self.fun, self.grad, &at.x, at.f, true)?;
        let mut a = Array2::zeros((self.rows.len(), self.n));
        for i in 0..self.rows.len() {
            let (fun, jac) = (self.rows[i].fun, self.rows[i].jac);
            // A gradient of the wrong length is replaced by differences.
            let jac = jac.filter(|jac| jac(&at.x.to_vec()).len() == self.n);
            let row = self.derivative(fun, jac, &at.x, at.c[i], false)?;
            a.row_mut(i).assign(&row);
        }
        Ok(Slopes { g, a })
    }

    /// The Hessian of the Lagrangian
    fn hessian(
        &mut self,
        at: &Values,
        multipliers: &Array1<f64>,
    ) -> Result<Option<Array2<f64>>, OptimizeError> {
        let Some(hess) = self.hess else {
            return Ok(None);
        };
        let mut h = hess(&at.x.to_vec());
        if h.dim() != (self.n, self.n) {
            return Err(OptimizeError::ValueError(format!(
                "The Hessian has the shape {:?} for {} variables",
                h.dim(),
                self.n
            )));
        }
        for (row, &multiplier) in self.rows.iter().zip(multipliers) {
            if multiplier != 0.0 {
                let mut fun = |x: &ArrayView1<f64>| (row.fun)(&x.to_vec());
                let mut problem =
                    descent::Problem::new(&mut fun, None, None, Some(&self.bounds), self.eps);
                h.scaled_add(-multiplier, &problem.hessian(&at.x)?);
            }
        }
        Ok(Some(h))
    }

    pub fn violations(&self, c: &Array1<f64>) -> Array1<f64> {
        c.iter()
            .zip(&self.rows)
            .map(|(&c, row)| if row.equality { c.abs() } else { (-c).max(0.0) })
            .collect()
    }

    /// The linearized constraints and the bounds for a step from `at`
    fn linear_rows(&self, at: &Values, offsets: &Array1<f64>, a: &Array2<f64>) -> Vec<LinearRow> {
        let mut rows: Vec<LinearRow> = self
            .rows
            .iter()
            .enumerate()
            .map(|(i, row)| LinearRow {
                normal: a.row(i).to_owned(),
                offset: offsets[i],
                equality: row.equality,
                soft: true,
            })
            .collect();
        for i in 0..self.n {
            let (lower, upper) = self.limits(i);
            for (bound, side) in [(lower, 1.0), (upper, -1.0)] {
                if bound.is_finite() {
                    let mut normal = Array1::zeros(self.n);
                    normal[i] = side;
                    rows.push(LinearRow {
                        normal,
                        offset: side * (at.x[i] - bound),
                        equality: false,
                        soft: false,
                    });
                }
            }
        }
        rows
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum Globalization {
    LineSearch,
    TrustRegion,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum Curvature {
    Bfgs,
    Sr1,
    /// Use the Hessian of the program, if it has one
    Exact,
}

#[derive(Debug, Clone)]
pub(crate) struct SqpSettings {
    pub max_iter: usize,
    pub ftol: f64,
    pub gtol: f64,
    pub ctol: f64,
    pub globalization: Globalization,
    pub curvature: Curvature,
    /// First radius of the trust region
    pub radius: f64,
}

/// How a constrained minimization ended
#[derive(Debug, Clone)]
pub(crate) struct NlpOutcome {
    pub at: Values,
    pub g: Array1<f64>,
    pub multipliers: Array1<f64>,
    pub violation: f64,
    /// Largest component of the gradient of the Lagrangian
    pub stationarity: f64,
    pub nit: usize,
    pub success: bool,
    pub message: String,
    /// The last weight of the violation in the penalty function
    pub penalty: f64,
    pub radius: f64,
}

impl NlpOutcome {
    /// The result with one entry of `constr` for each constraint that is not a bound
    pub fn into_results(self, nfev: usize, njev: usize) -> OptimizeResults<f64> {
        OptimizeResults {
            x: self.at.x,
            fun: self.at.f,
            jac: Some(self.g.to_vec()),
            hess: None,
            constr: Some(self.at.c),
            nit: self.nit,
            nfev,
            njev,
            success: self.success,
            status: if self.success { 0 } else { 1 },
            message: self.message,
            ..OptimizeResults::default()
        }
    }
}

pub(crate) fn largest(v: &Array1<f64>) -> f64 {
    v.iter().fold(0.0, |m: f64, v| m.max(v.abs()))
}

/// A matrix near to `h` that is positive definite
pub(crate) fn positive_definite(h: &Array2<f64>) -> Array2<f64> {
    let n = h.nrows();
    let mut shifted = (h + &h.t()) * 0.5;
    let scale = h.iter().fold(1e-8, |m: f64, v| m.max(v.abs()));
    let mut shift = 0.0;
    while cholesky(&(&shifted - &(Array2::<f64>::eye(n) * (1e-8 * scale)))).is_none() {
        let next = if shift == 0.0 {
            1e-6 * scale
        } else {
            4.0 * shift
        };
        if !next.is_finite() || next > 1e6 * scale {
            return Array2::eye(n) * scale;
        }
        for i in 0..n {
            shifted[[i, i]] += next - shift;
        }
        shift = next;
    }
    shifted
}

/// Powell's damped BFGS formula, or the symmetric rank-one formula
fn update_matrix(b: &mut Array2<f64>, s: &Array1<f64>, y: &Array1<f64>, curvature: Curvature) {
    let n = s.len();
    let bs = b.dot(s);
    if curvature == Curvature::Sr1 {
        let r = y - &bs;
        let rs = r.dot(s);
        if rs.abs() > 1e-8 * (r.dot(&r) * s.dot(s)).sqrt() {
            for i in 0..n {
                for j in 0..n {
                    b[[i, j]] += r[i] * r[j] / rs;
                }
            }
        }
        return;
    }
    let sbs = s.dot(&bs);
    let sy = s.dot(y);
    if !(sbs > 0.0) {
        return;
    }
    let y = if sy < 0.2 * sbs {
        let theta = 0.8 * sbs / (sbs - sy);
        y * theta + &bs * (1.0 - theta)
    } else {
        y.clone()
    };
    let sy = s.dot(&y);
    for i in 0..n {
        for j in 0..n {
            b[[i, j]] += y[i] * y[j] / sy - bs[i] * bs[j] / sbs;
        }
    }
}

/// The quadratic program of one iteration
fn subproblem(
    b: &Array2<f64>,
    g: &Array1<f64>,
    rows: &[LinearRow],
    penalty: f64,
    hard: bool,
) -> Result<QpSolution, QpFailure> {
    if hard {
        match solve_qp(b, g, rows) {
            Err(_) => {}
            solved => return solved,
        }
    }
    solve_elastic(b, g, rows, penalty)
}

fn with_region(mut rows: Vec<LinearRow>, n: usize, radius: f64) -> Vec<LinearRow> {
    for i in 0..n {
        for side in [1.0, -1.0] {
            let mut normal = Array1::zeros(n);
            normal[i] = side;
            rows.push(LinearRow {
                normal,
                offset: radius,
                equality: false,
                soft: false,
            });
        }
    }
    rows
}

/// Minimize a nonlinear program from a start within its bounds
pub(crate) fn minimize_nlp(
    nlp: &mut Nlp<'_>,
    x0: &[f64],
    settings: &SqpSettings,
) -> Result<NlpOutcome, OptimizeError> {
    let n = x0.len();
    let m = nlp.rows.len();
    let x0 = nlp.start(x0)?;
    let mut at = nlp.values(x0);
    if !at.f.is_finite() || at.c.iter().any(|v| !v.is_finite()) {
        return Err(OptimizeError::ComputationError(
            "The functions are not finite at the initial guess".to_string(),
        ));
    }
    let mut slopes = nlp.slopes(&at)?;
    let trust = settings.globalization == Globalization::TrustRegion;
    let mut curvature = settings.curvature;
    if curvature == Curvature::Exact && nlp.hess.is_none() {
        curvature = Curvature::Bfgs;
    }

    let mut b = Array2::<f64>::eye(n);
    let mut fresh = true;
    let mut multipliers: Array1<f64> = Array1::zeros(m);
    let mut penalty: f64 = 1.0;
    let mut radius = settings.radius;
    let mut stationarity = f64::INFINITY;
    let mut nit = 0;
    let mut stalls = 0;

    let (success, message) = loop {
        if curvature == Curvature::Exact {
            if let Some(h) = nlp.hessian(&at, &multipliers)? {
                b = h;
            }
        }
        let convex = if curvature == Curvature::Bfgs {
            b.clone()
        } else {
            positive_definite(&b)
        };
        let violation = nlp.violations(&at.c);
        let worst = largest(&violation);
        let rows = nlp.linear_rows(&at, &at.c, &slopes.a);
        let bounded = |rows: Vec<LinearRow>| {
            if trust {
                with_region(rows, n, radius)
            } else {
                rows
            }
        };
        let mut solved = subproblem(&convex, &slopes.g, &bounded(rows.clone()), penalty, !trust);
        if trust {
            // The penalty has to exceed the multipliers, or the minimum of the penalty function
            // does not satisfy the constraints.
            for _ in 0..20 {
                let Ok(solution) = &solved else { break };
                let linear = &at.c + &slopes.a.dot(&solution.d);
                let left = largest(&nlp.violations(&linear));
                if left <= 1e-10 * (1.0 + worst) || penalty > 1e12 {
                    break;
                }
                // Is it the penalty or the region that stands in the way?
                let feasible =
                    solve_elastic(&convex, &slopes.g, &bounded(rows.clone()), 1e3 * penalty);
                let Ok(feasible) = feasible else { break };
                let linear = &at.c + &slopes.a.dot(&feasible.d);
                if largest(&nlp.violations(&linear)) > 0.5 * left {
                    break;
                }
                penalty *= 10.0;
                solved = solve_elastic(&convex, &slopes.g, &bounded(rows.clone()), penalty);
            }
        }
        let Ok(solution) = solved else {
            if !fresh {
                b = Array2::eye(n);
                fresh = true;
                continue;
            }
            break (
                false,
                "The quadratic subproblem could not be solved".to_string(),
            );
        };
        let d = solution.d.clone();
        let current: Array1<f64> = solution.multipliers.iter().take(m).copied().collect();
        let bd = convex.dot(&d);
        let size = largest(&d);
        // What the bounds (and the region) carry is the difference to the gradient.
        stationarity = largest(&bd);
        let complementarity: f64 = current
            .iter()
            .zip(&at.c)
            .zip(&nlp.rows)
            .filter(|(_, row)| !row.equality)
            .map(|((l, c), _)| (l * c).abs())
            .fold(0.0, f64::max);
        let inside = !trust || size < 0.999 * radius;
        let scale = 1.0 + largest(&slopes.g);
        let at_bounds: f64 = rows[m..]
            .iter()
            .zip(solution.multipliers.iter().skip(m))
            .map(|(row, l)| (row.offset * l).abs())
            .fold(0.0, f64::max);
        let value = at.f.abs();
        let kkt = |factor: f64| {
            inside
                && worst <= settings.ctol * if factor > 1.0 { 10.0 } else { 1.0 }
                && stationarity <= factor * settings.gtol * scale
                && complementarity.max(at_bounds)
                    <= factor * settings.ftol.max(1e-12) * (1.0 + value)
        };
        multipliers = current;
        if kkt(1.0) {
            break (true, descent::CONVERGED.to_string());
        }
        if nit >= settings.max_iter {
            break (false, descent::MAX_ITERATIONS.to_string());
        }
        if at.f < -1e25 || largest(&at.x) > 1e25 {
            break (
                false,
                "The function seems to have no lower bound".to_string(),
            );
        }
        nit += 1;

        let needed = largest(&multipliers);
        if !trust {
            penalty = if penalty < 1.1 * needed {
                2.0 * needed
            } else if nit % 5 == 0 {
                penalty.min(10.0 * needed.max(0.1))
            } else {
                penalty
            };
        }
        let merit = |v: &Values, nlp: &Nlp<'_>| v.f + penalty * nlp.violations(&v.c).sum();
        let phi = merit(&at, nlp);
        let linear_violation =
            |d: &Array1<f64>, nlp: &Nlp<'_>| nlp.violations(&(&at.c + &slopes.a.dot(d))).sum();
        let gain = penalty * (violation.sum() - linear_violation(&d, nlp));
        let noise = 32.0
            * f64::EPSILON
            * (1.0 + at.f.abs() + penalty * at.c.iter().map(|v| v.abs()).sum::<f64>());

        // A step that corrects the curvature of the constraints, without which the penalty
        // function can reject good steps near the minimum (Maratos' effect)
        let correct = |nlp: &mut Nlp<'_>, full: &Values| -> Option<Values> {
            if m == 0 || full.c.iter().any(|v| !v.is_finite()) {
                return None;
            }
            let offsets = &full.c - &slopes.a.dot(&d);
            let rows = bounded(nlp.linear_rows(&at, &offsets, &slopes.a));
            let step = subproblem(&convex, &slopes.g, &rows, penalty, !trust)
                .ok()?
                .d;
            let size_of = largest(&step);
            (size_of <= 2.0 * size).then(|| {
                let x = nlp.projected(&at.x + &step);
                nlp.values(x)
            })
        };

        let mut accepted = None;
        if trust {
            let predicted = -slopes.g.dot(&d) - 0.5 * d.dot(&bd) + gain;
            if !(predicted > 0.0) {
                break (
                    kkt(1e3),
                    "The model promises no further decrease".to_string(),
                );
            }
            let x = nlp.projected(&at.x + &d);
            let mut next = nlp.values(x);
            let ratio_of = |v: &Values, nlp: &Nlp<'_>| {
                let actual = phi - merit(v, nlp);
                if !actual.is_finite() {
                    f64::NEG_INFINITY
                } else if predicted <= noise && actual.abs() <= noise {
                    1.0
                } else {
                    actual / predicted
                }
            };
            let mut ratio = ratio_of(&next, nlp);
            if ratio < 0.75 && worst.max(largest(&nlp.violations(&next.c))) > 0.0 {
                if let Some(corrected) = correct(nlp, &next) {
                    let other = ratio_of(&corrected, nlp);
                    if other > ratio {
                        (next, ratio) = (corrected, other);
                    }
                }
            }
            if ratio < 0.25 {
                radius = 0.25 * size.min(radius);
            } else if ratio > 0.75 && !inside {
                radius *= 2.0;
            }
            if ratio > 1e-4 {
                accepted = Some(next);
            } else if radius < 1e-14 * (1.0 + largest(&at.x)) {
                break (
                    kkt(1e3),
                    format!("The trust region vanished; the KKT residual is {stationarity:.3e}"),
                );
            }
        } else {
            let slope = (slopes.g.dot(&d) - gain).min(-0.5 * d.dot(&bd));
            let mut alpha = 1.0;
            for trial in 0..50 {
                let x = nlp.projected(&at.x + &(&d * alpha));
                if x == at.x {
                    break;
                }
                let next = nlp.values(x);
                let limit = phi + 1e-4 * alpha * slope;
                let value = merit(&next, nlp);
                if value <= limit || (value <= phi + noise && -alpha * slope <= noise) {
                    accepted = Some(next);
                    break;
                }
                if trial == 0 {
                    if let Some(corrected) = correct(nlp, &next) {
                        if merit(&corrected, nlp) <= limit {
                            accepted = Some(corrected);
                            break;
                        }
                    }
                }
                let guess = -0.5 * slope * alpha * alpha / (value - phi - slope * alpha);
                alpha = if guess.is_finite() {
                    guess.clamp(0.1 * alpha, 0.5 * alpha)
                } else {
                    0.1 * alpha
                };
            }
            if accepted.is_none() {
                if !fresh && curvature != Curvature::Exact {
                    b = Array2::eye(n);
                    fresh = true;
                    continue;
                }
                break (
                    kkt(1e3),
                    format!("No step decreases the penalty function; the KKT residual is {stationarity:.3e}"),
                );
            }
        }

        let Some(next) = accepted else {
            continue;
        };
        let next_slopes = nlp.slopes(&next)?;
        let s = &next.x - &at.x;
        let lagrangian = |slopes: &Slopes| &slopes.g - &multipliers.dot(&slopes.a);
        let y = lagrangian(&next_slopes) - lagrangian(&slopes);
        if fresh {
            let (sy, ss) = (s.dot(&y), s.dot(&s));
            if sy > 1e-8 * (ss * y.dot(&y)).sqrt() {
                b = Array2::eye(n) * (y.dot(&y) / sy);
            }
            fresh = false;
        }
        update_matrix(&mut b, &s, &y, curvature);
        if b.iter().any(|v| !v.is_finite()) {
            b = Array2::eye(n);
            fresh = true;
        }

        let small = largest(&s) <= 1e-12 * (1.0 + largest(&next.x));
        stalls = if small { stalls + 1 } else { 0 };
        at = next;
        slopes = next_slopes;
        if stalls >= 5 {
            break (
                kkt(1e3),
                format!("The steps became too small; the KKT residual is {stationarity:.3e}"),
            );
        }
    };

    Ok(NlpOutcome {
        violation: largest(&nlp.violations(&at.c)),
        g: slopes.g,
        at,
        multipliers,
        stationarity,
        nit,
        success,
        message,
        penalty,
        radius,
    })
}

/// Run the core with the options of `minimize_constrained`
pub(crate) fn minimize_with_options(
    fun: Function<'_>,
    grad: Option<VectorFunction<'_>>,
    hess: Option<MatrixFunction<'_>>,
    x0: &[f64],
    constraints: &[Constraint],
    options: &Options,
    globalization: Globalization,
    curvature: Curvature,
) -> Result<OptimizeResults<f64>, OptimizeError> {
    let mut nlp = Nlp::new(
        x0.len(),
        fun,
        grad,
        hess,
        rows_of(constraints),
        box_of(constraints, x0.len())?,
        options.eps.unwrap_or(0.0),
    );
    let settings = SqpSettings {
        max_iter: options.maxiter.unwrap_or(100 * x0.len().max(5)),
        ftol: options.ftol.unwrap_or(1e-8),
        gtol: options.gtol.unwrap_or(1e-8),
        ctol: options.ctol.unwrap_or(1e-8),
        globalization,
        curvature,
        radius: 1.0,
    };
    let outcome = minimize_nlp(&mut nlp, x0, &settings)?;
    if options.disp {
        println!(
            "{} f = {:.10e}, violation = {:.3e}, {} iterations",
            outcome.message, outcome.at.f, outcome.violation, outcome.nit
        );
    }
    Ok(outcome.into_results(nlp.nfev, nlp.ngev))
}
