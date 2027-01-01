//! Multistep methods of variable order and step size
//!
//! Backward differentiation formulas of order 1 to 5 for stiff problems and DAEs, and Adams
//! methods of order 1 to 12 for the others. The coefficients are those of the polynomials through
//! the points that are really there, so a change of the step size needs no interpolation.
//!
//! - Brenan, Campbell & Petzold, "Numerical Solution of Initial-Value Problems in
//!   Differential-Algebraic Equations", chapter 5
//! - Shampine & Gordon, "Computer Solution of Ordinary Differential Equations", chapters 5-7
//! - Petzold, SIAM J. Sci. Stat. Comput. 4, 1983 (the change between the families)

use super::system::{initial_slope, Contraction, ImplicitSystem, Lu, Newton};
use super::{first_step, lagrange, real, rms, Interval, Settings, Trajectory};
use crate::error::IntegrateResult;
use crate::IntegrateFloat;
use scirs2_core::ndarray::{Array1, Array2, Zip};
use std::collections::VecDeque;

const BDF_ORDERS: usize = 5;
const ADAMS_ORDERS: usize = 12;

/// `-hλ` up to which the Adams pairs of order 1, 2, … are stable, from the roots of their
/// characteristic polynomials
const ADAMS_STABILITY: [f64; ADAMS_ORDERS] = [
    2.0, 2.4, 1.934, 1.41, 1.038, 0.772, 0.578, 0.438, 0.336, 0.262, 0.21, 0.06,
];

/// Nodes and weights of the Gauss-Legendre rule for `[-1, 1]` that is exact up to degree 13
const GAUSS: [(f64, f64); 7] = [
    (-0.949_107_912_342_758_5, 0.129_484_966_168_869_7),
    (-0.741_531_185_599_394_4, 0.279_705_391_489_276_7),
    (-0.405_845_151_377_397_2, 0.381_830_050_505_118_9),
    (0.0, 0.417_959_183_673_469_4),
    (0.405_845_151_377_397_2, 0.381_830_050_505_118_9),
    (0.741_531_185_599_394_4, 0.279_705_391_489_276_7),
    (0.949_107_912_342_758_5, 0.129_484_966_168_869_7),
];

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum Family {
    Bdf,
    /// Adams methods until the problem turns out to be stiff, and again when it is not any more
    Automatic,
}

struct Node<F: IntegrateFloat> {
    t: F,
    y: Array1<F>,
    yp: Array1<F>,
}

/// A step that may be accepted
struct Step<F: IntegrateFloat> {
    node: Node<F>,
    /// Errors, relative to the tolerances, of the orders below, at and above the one in use
    errors: [Option<F>; 3],
    /// Estimate of the largest eigenvalue, if the step gives one
    lipschitz: Option<F>,
}

/// The derivatives of the equations, and the factors of the matrix of Newton's method
struct Linearization<F: IntegrateFloat> {
    gy: Array2<F>,
    gyp: Array2<F>,
    factors: Option<(F, Lu<F>)>,
}

struct Method<'a, F: IntegrateFloat> {
    system: &'a mut dyn ImplicitSystem<F>,
    settings: &'a Settings<F>,
    /// The latest points, newest first
    nodes: VecDeque<Node<F>>,
    /// The oldest point was made up from the slope at the start
    invented: bool,
    stiff: bool,
    order: usize,
    linearization: Option<Linearization<F>>,
    n_lu: usize,
    n_jac: usize,
}

pub(crate) fn integrate<F: IntegrateFloat>(
    system: &mut dyn ImplicitSystem<F>,
    t_span: [F; 2],
    y0: Array1<F>,
    slope: Option<Array1<F>>,
    settings: &Settings<F>,
    family: Family,
) -> IntegrateResult<Trajectory<F>> {
    let interval = Interval::new(t_span, settings.min_step, settings.max_step)?;
    let length = interval.end - interval.start;
    let slope = match slope {
        Some(slope) => slope,
        None if length == F::zero() => Array1::zeros(y0.len()),
        None => initial_slope(system, interval.start, &y0, length, settings)?,
    };
    let mut trajectory = Trajectory::new(interval.start, y0.clone(), slope.clone());
    if length == F::zero() {
        trajectory.complete = true;
        return Ok(trajectory);
    }
    let mut h = match settings.first_step {
        Some(h) => h.abs(),
        None => first_step(system, &interval, &y0, &slope, settings),
    };
    let mut method = Method {
        system,
        settings,
        nodes: VecDeque::from([Node {
            t: interval.start,
            y: y0,
            yp: slope,
        }]),
        invented: false,
        stiff: family == Family::Bdf,
        order: 1,
        linearization: None,
        n_lu: 0,
        n_jac: 0,
    };

    let mut same = 0; // steps with the same order and size
    let mut failures = 0;
    let mut suspicions = 0;
    let mut since_switch = 0;
    while trajectory.accepted < settings.max_steps {
        let t = method.nodes[0].t;
        let (size, last) = interval.fit(t, h);
        let t_new = if last { interval.end } else { t + size };
        let attempt = if method.stiff {
            method.bdf_step(t_new)?
        } else {
            method.adams_step(t_new)?
        };
        let error = attempt.as_ref().and_then(|step| step.errors[1]);
        let (Some(step), Some(error)) = (attempt, error.filter(|e| *e <= F::one())) else {
            trajectory.rejected += 1;
            failures += 1;
            same = 0;
            let factor = match error {
                Some(error) if error.is_finite() => {
                    growth(error, method.order).max(real(0.2)).min(real(0.9))
                }
                _ => real(0.25),
            };
            h = interval.shorter(t, size, factor)?;
            if failures >= 3 && method.order > 1 {
                // The past does not tell about the future here.
                method.order = 1;
                method.nodes.truncate(2);
            }
            continue;
        };

        trajectory.accepted += 1;
        trajectory.t.push(step.node.t);
        trajectory.y.push(step.node.y.clone());
        trajectory.yp.push(step.node.yp.clone());
        let errors = step.errors;
        let lipschitz = step.lipschitz;
        method.accept(step.node);
        if last {
            trajectory.complete = true;
            break;
        }

        same += 1;
        since_switch += 1;
        let current = growth(error, method.order);
        h = size;
        if failures > 0 {
            // No increase right after a failure
            h = size * current.min(F::one());
        } else if same > method.order {
            let mut best = (current, method.order);
            let candidates = [
                (errors[0], method.order - 1, 1.3),
                (errors[2], method.order + 1, 1.4),
            ];
            for (error, order, bias) in candidates {
                if let Some(error) = error {
                    let factor = growth(error * real(bias), order);
                    if factor > best.0 {
                        best = (factor, order);
                    }
                }
            }
            if best.0 >= real(1.2) {
                let limit = match method.order {
                    1 => 8.0,
                    2 => 4.0,
                    _ => 2.0,
                };
                method.order = best.1;
                h = size * best.0.min(real(limit));
                same = 0;
            } else {
                h = size * current.min(F::one());
            }
        } else if current < F::one() {
            h = size * current;
        }
        failures = 0;

        if family == Family::Automatic {
            let Some(lipschitz) = lipschitz else {
                continue;
            };
            let limit = real::<F>(ADAMS_STABILITY[method.order.min(ADAMS_ORDERS) - 1]);
            if method.stiff {
                // The Adams method must be able to go at least as far.
                if since_switch > 20 && h * lipschitz < real::<F>(0.4) * limit {
                    method.stiff = false;
                    method.linearization = None;
                    suspicions = 0;
                    since_switch = 0;
                    same = 0;
                    trajectory.switches[1] += 1;
                }
            } else {
                if size * lipschitz > real::<F>(0.5) * limit {
                    suspicions += 1;
                } else if suspicions > 0 {
                    suspicions -= 1;
                }
                if suspicions >= 10 {
                    method.stiff = true;
                    method.order = method.order.min(method.largest_order());
                    since_switch = 0;
                    same = 0;
                    trajectory.switches[0] += 1;
                }
            }
        }
    }
    trajectory.n_eval = method.system.evaluations();
    trajectory.n_lu = method.n_lu;
    trajectory.n_jac = method.n_jac;
    Ok(trajectory)
}

/// By which factor the step can change so that the error just stays within the tolerances
fn growth<F: IntegrateFloat>(error: F, order: usize) -> F {
    let error = error.max(real(1e-10));
    real::<F>(0.9) * error.powf(-F::one() / real((order + 1) as f64))
}

impl<F: IntegrateFloat> Method<'_, F> {
    fn largest_order(&self) -> usize {
        let largest = if self.stiff { BDF_ORDERS } else { ADAMS_ORDERS };
        let wanted = self.settings.max_order.unwrap_or(largest);
        wanted.clamp(1, largest)
    }

    fn accept(&mut self, node: Node<F>) {
        self.nodes.push_front(node);
        if self.invented {
            self.nodes.pop_back();
            self.invented = false;
        }
        self.nodes.truncate(ADAMS_ORDERS + 2);
    }

    /// The tolerances, with those of components of a higher index divided by powers of the step
    fn scale(&self, y: &Array1<F>, h: F) -> Array1<F> {
        let mut scale = self.settings.scale(&self.nodes[0].y, y);
        for (i, scale) in scale.iter_mut().enumerate() {
            for _ in 1..self.system.index(i) {
                *scale /= h.min(F::one());
            }
        }
        scale
    }

    /// `Σ weightᵢ vᵢ` over the newest points
    fn combine(
        &self,
        weights: &[F],
        pick: impl Fn(&Node<F>) -> &Array1<F>,
        origin: Option<&Array1<F>>,
    ) -> Array1<F> {
        let mut sum = Array1::zeros(self.nodes[0].y.len());
        for (weight, node) in weights.iter().zip(&self.nodes) {
            match origin {
                Some(origin) => Zip::from(&mut sum)
                    .and(pick(node))
                    .and(origin)
                    .for_each(|s, &v, &o| *s += *weight * (v - o)),
                None => sum.scaled_add(*weight, pick(node)),
            }
        }
        sum
    }

    fn times(&self, count: usize) -> Vec<F> {
        self.nodes.iter().take(count).map(|node| node.t).collect()
    }

    /// Value and slope at `t` of the polynomial through the newest `order + 1` points
    fn extrapolate(&self, t: F, order: usize) -> (Array1<F>, Array1<F>) {
        let times = self.times(order + 1);
        let values = lagrange(&times, t);
        let slopes: Vec<F> = values
            .iter()
            .enumerate()
            .map(|(i, value)| {
                let others = (0..times.len()).filter(|&j| j != i);
                *value * others.map(|j| F::one() / (t - times[j])).sum::<F>()
            })
            .collect();
        // The weights of the values add up to one, those of the slopes to zero.
        let newest = &self.nodes[0].y;
        (
            self.combine(&values, |node| &node.y, Some(newest)) + newest,
            self.combine(&slopes, |node| &node.y, Some(newest)),
        )
    }

    /// The coefficient of the new value in the formula of the given order
    fn leading(&self, t: F, order: usize) -> F {
        self.nodes
            .iter()
            .take(order)
            .map(|node| F::one() / (t - node.t))
            .sum()
    }

    /// Nothing if Newton's method does not converge
    fn bdf_step(&mut self, t: F) -> IntegrateResult<Option<Step<F>>> {
        let h = t - self.nodes[0].t;
        if self.nodes.len() == 1 {
            let start = &self.nodes[0];
            let mut y = start.y.clone();
            y.scaled_add(-h, &start.yp);
            self.nodes.push_back(Node {
                t: start.t - h,
                y,
                yp: start.yp.clone(),
            });
            self.invented = true;
        } else if self.invented {
            let (slope, start) = (self.nodes[0].yp.clone(), self.nodes[0].y.clone());
            self.nodes[1].t = self.nodes[0].t - h;
            self.nodes[1].y = start - slope * h;
        }
        let order = self.order.min(self.nodes.len() - 1).min(BDF_ORDERS);
        self.order = order;
        let (predicted, slope) = self.extrapolate(t, order);
        let alpha = self.leading(t, order);
        let Some((y, yp)) = self.solve(t, h, alpha, &predicted, &slope)? else {
            return Ok(None);
        };

        // With `y(t) - p(t) = D Π (t - tᵢ)`, the slopes differ by `D` times the product without
        // the last factor.
        let scale = self.scale(&y, h);
        let estimate = |order: usize| {
            let predicted = self.extrapolate(t, order).0;
            let span = t - self.nodes[order].t;
            rms(&(&y - &predicted), &scale) / (self.leading(t, order) * span)
        };
        let points = self.nodes.len() - usize::from(self.invented);
        let above = order + 1;
        let errors = [
            (order > 1).then(|| estimate(order - 1)),
            Some(estimate(order)),
            (above <= self.largest_order() && points > above).then(|| estimate(above)),
        ];
        let lipschitz = self.linearization.as_ref().map(|linearization| {
            let norm = |row: (usize, scirs2_core::ndarray::ArrayView1<F>)| {
                row.1
                    .iter()
                    .zip(&scale)
                    .map(|(v, s)| v.abs() * *s)
                    .sum::<F>()
                    / scale[row.0]
            };
            linearization
                .gy
                .rows()
                .into_iter()
                .enumerate()
                .map(norm)
                .fold(F::zero(), F::max)
        });
        Ok(Some(Step {
            node: Node { t, y, yp },
            errors,
            lipschitz,
        }))
    }

    /// Solve `G(t, y, slope + α (y - predicted)) = 0`
    fn solve(
        &mut self,
        t: F,
        h: F,
        alpha: F,
        predicted: &Array1<F>,
        slope: &Array1<F>,
    ) -> IntegrateResult<Option<(Array1<F>, Array1<F>)>> {
        let scale = self.scale(predicted, h);
        loop {
            let fresh = self.linearization.is_none();
            let mut linearization = match self.linearization.take() {
                Some(linearization) => linearization,
                None => {
                    self.n_jac += 1;
                    let Ok((gy, gyp)) =
                        self.system.jacobians(t, predicted, slope, h, self.settings)
                    else {
                        return Ok(None);
                    };
                    Linearization {
                        gy,
                        gyp,
                        factors: None,
                    }
                }
            };
            let usable = linearization
                .factors
                .as_ref()
                .is_some_and(|(of, _)| (alpha / *of - F::one()).abs() < real(0.25));
            if !usable {
                self.n_lu += 1;
                let matrix = &linearization.gy + &(&linearization.gyp * alpha);
                linearization.factors = Lu::new(matrix).map(|lu| (alpha, lu));
            }
            let Some((of, lu)) = &linearization.factors else {
                return Ok(None);
            };

            // Makes up for a matrix with another α
            let relaxation = real::<F>(2.0) / (F::one() + alpha / *of);
            let (mut y, mut yp) = (predicted.clone(), slope.clone());
            let mut contraction = Contraction::new(self.settings, 6);
            let end = loop {
                let residual = self.system.residual(t, &y, &yp)?;
                let change = lu.solve(&residual) * relaxation;
                y.scaled_add(-F::one(), &change);
                yp.scaled_add(-alpha, &change);
                if let Some(end) = contraction.note(rms(&change, &scale)) {
                    break end;
                }
            };
            match end {
                Newton::Converged(rate) => {
                    if rate < real(0.3) {
                        self.linearization = Some(linearization);
                    }
                    return Ok(Some((y, yp)));
                }
                Newton::Failed if fresh => return Ok(None),
                Newton::Failed => {}
            }
        }
    }

    /// Nothing if the slopes are not finite
    fn adams_step(&mut self, t: F) -> IntegrateResult<Option<Step<F>>> {
        let start = self.nodes[0].t;
        let h = t - start;
        let order = self.order.min(self.nodes.len());
        self.order = order;
        let times = self.times(order + 1);
        let half = h * real(0.5);
        let integral = |f: &dyn Fn(F) -> F| {
            GAUSS
                .iter()
                .map(|(node, weight)| {
                    real::<F>(*weight) * f(start + half * (F::one() + real(*node)))
                })
                .sum::<F>()
                * half
        };
        let weights: Vec<F> = (0..order)
            .map(|i| integral(&|s| lagrange_factor(&times[..order], i, s)))
            .collect();
        let origin = &self.nodes[0].y;
        let change = self.combine(&weights, |node| &node.yp, None);
        let predicted = origin + &change;
        let Some(slope) = self.system.slope(t, &predicted) else {
            return Ok(None);
        };
        // The polynomial through one point more differs by a multiple of `Π (t - tᵢ)`.
        let difference = |order: usize| {
            let values = lagrange(&times[..order], t);
            &slope - &self.combine(&values, |node| &node.yp, None)
        };
        let above = order + 1;
        let differences = [
            (order > 1).then(|| difference(order - 1)),
            Some(difference(order)),
            (above <= self.largest_order() && self.nodes.len() >= above).then(|| difference(above)),
        ];
        let product = |order: usize, s: F| {
            times[..order]
                .iter()
                .map(|node| (s - *node) / (t - *node))
                .fold(F::one(), |product, factor| product * factor)
        };
        let correction = integral(&|s| product(order, s));
        // Added to the change, and not to the value, to keep the digits
        let y = match &differences[1] {
            Some(difference) => origin + &(&change + &(difference * correction)),
            None => return Ok(None),
        };
        let Some(yp) = self.system.slope(t, &y) else {
            return Ok(None);
        };
        if y.iter().chain(&yp).any(|v| !v.is_finite()) {
            return Ok(None);
        }

        let scale = self.scale(&y, h);
        let errors = std::array::from_fn(|i| {
            differences[i].as_ref().map(|difference| {
                let order = order + i - 1;
                let weight = integral(&|s| product(order, s) - product(order - 1, s));
                rms(difference, &scale) * weight.abs()
            })
        });
        let moved = rms(&(&y - &predicted), &scale);
        let rounding = rms(&y, &scale) * F::epsilon() * real(100.0);
        let lipschitz = (moved > rounding).then(|| rms(&(&yp - &slope), &scale) / moved);
        Ok(Some(Step {
            node: Node { t, y, yp },
            errors,
            lipschitz,
        }))
    }
}

/// The Lagrange polynomial of node `i`
fn lagrange_factor<F: IntegrateFloat>(nodes: &[F], i: usize, at: F) -> F {
    (0..nodes.len())
        .filter(|&j| j != i)
        .map(|j| (at - nodes[j]) / (nodes[i] - nodes[j]))
        .fold(F::one(), |product, factor| product * factor)
}
