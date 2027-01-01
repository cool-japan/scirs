//! Radau IIA method of order 5 for `G(t, y, y') = 0`
//!
//! Hairer & Wanner, "Solving Ordinary Differential Equations II", sections IV.8 and VII.

use super::system::{initial_slope, Contraction, ImplicitSystem, Lu, Newton};
use super::{first_step, lagrange, real, rms, Interval, Settings, Trajectory};
use crate::error::IntegrateResult;
use crate::IntegrateFloat;
use scirs2_core::ndarray::{s, Array1, Array2};

/// The constants of the method
struct Tableau<F> {
    c: [F; 3],
    /// Inverse of the matrix of the coefficients
    inverse: [[F; 3]; 3],
    /// Real eigenvalue of the inverse
    eigenvalue: F,
    /// Weights of the stages in the error estimate
    error: [F; 3],
}

impl<F: IntegrateFloat> Tableau<F> {
    fn new() -> Self {
        let root = 6f64.sqrt();
        let c = [(4.0 - root) / 10.0, (4.0 + root) / 10.0, 1.0];
        // The stages are values of a polynomial of degree 3 that is zero at 0. The inverse maps
        // them to its slopes.
        let nodes = [0.0, c[0], c[1], c[2]];
        let slope = |i: usize, j: usize| -> f64 {
            // Derivative at `cᵢ` of the Lagrange polynomial of `cⱼ`
            let (at, node) = (i + 1, j + 1);
            if at == node {
                (0..4)
                    .filter(|&k| k != node)
                    .map(|k| 1.0 / (nodes[node] - nodes[k]))
                    .sum()
            } else {
                let factors: f64 = (0..4)
                    .filter(|&k| k != node && k != at)
                    .map(|k| (nodes[at] - nodes[k]) / (nodes[node] - nodes[k]))
                    .product();
                factors / (nodes[node] - nodes[at])
            }
        };
        let cubic = 3f64.cbrt();
        Tableau {
            c: c.map(real),
            inverse: std::array::from_fn(|i| std::array::from_fn(|j| real(slope(i, j)))),
            eigenvalue: real(3.0 + cubic * cubic - cubic),
            error: [
                (-13.0 - 7.0 * root) / 3.0,
                (-13.0 + 7.0 * root) / 3.0,
                -1.0 / 3.0,
            ]
            .map(real),
        }
    }
}

struct Linearization<F: IntegrateFloat> {
    gy: Array2<F>,
    gyp: Array2<F>,
    /// Step size, factors for the stages, factors for the error estimate
    factors: Option<(F, Lu<F>, Lu<F>)>,
}

/// The stages minus the value at the start of the step
type Stages<F> = [Array1<F>; 3];

pub(crate) fn integrate<F: IntegrateFloat>(
    system: &mut dyn ImplicitSystem<F>,
    t_span: [F; 2],
    y0: Array1<F>,
    slope: Option<Array1<F>>,
    settings: &Settings<F>,
) -> IntegrateResult<Trajectory<F>> {
    let interval = Interval::new(t_span, settings.min_step, settings.max_step)?;
    let length = interval.end - interval.start;
    let n = y0.len();
    let mut slope = match slope {
        Some(slope) => slope,
        None if length == F::zero() => Array1::zeros(n),
        None => initial_slope(system, interval.start, &y0, length, settings)?,
    };
    let mut trajectory = Trajectory::new(interval.start, y0.clone(), slope.clone());
    if length == F::zero() {
        trajectory.complete = true;
        return Ok(trajectory);
    }
    let tableau = Tableau::<F>::new();
    let mut h = match settings.first_step {
        Some(h) => h.abs(),
        None => first_step(system, &interval, &y0, &slope, settings),
    };
    let (mut t, mut y) = (interval.start, y0);
    let mut linearization: Option<Linearization<F>> = None;
    let mut previous: Option<(F, Stages<F>)> = None;
    let mut careful = true; // after a failure, and at the start

    while trajectory.accepted < settings.max_steps {
        let (size, last) = interval.fit(t, h);
        let scale = |other: &Array1<F>, system: &dyn ImplicitSystem<F>| {
            let mut scale = settings.scale(&y, other);
            for (i, scale) in scale.iter_mut().enumerate() {
                for _ in 1..system.index(i) {
                    *scale /= size.min(F::one());
                }
            }
            scale
        };

        let fresh = linearization.is_none();
        let mut current = match linearization.take() {
            Some(current) => current,
            None => {
                trajectory.n_jac += 1;
                let (gy, gyp) = system.jacobians(t, &y, &slope, size, settings)?;
                Linearization {
                    gy,
                    gyp,
                    factors: None,
                }
            }
        };
        if !current
            .factors
            .as_ref()
            .is_some_and(|(of, _, _)| (*of - size).abs() <= size * F::epsilon() * real(8.0))
        {
            trajectory.n_lu += 2;
            current.factors = factors(&current, size, &tableau);
        }
        let Some((_, for_stages, for_error)) = &current.factors else {
            trajectory.rejected += 1;
            h = interval.shorter(t, size, real(0.3))?;
            if !fresh {
                h = size;
            } else {
                linearization = Some(current);
            }
            continue;
        };

        let guess = extrapolated(&previous, size, n, &tableau);
        let weights = scale(&y, &*system);
        let solved = solve_stages(
            system, t, &y, size, guess, for_stages, &weights, &tableau, settings,
        )?;
        let Some((stages, rate)) = solved else {
            if !fresh {
                // Try again with the derivatives at this point.
                continue;
            }
            trajectory.rejected += 1;
            careful = true;
            linearization = Some(current);
            h = interval.shorter(t, size, real(0.3))?;
            continue;
        };

        let y_new = &y + &stages[2];
        let weights = scale(&y_new, &*system);
        // For `y' = f(t, y)` this is `(γ/h - J)⁻¹ (f(t, y) + Σ eᵢ zᵢ / h)`.
        let mut defect = slope.clone();
        for (weight, stage) in tableau.error.iter().zip(&stages) {
            defect.scaled_add(*weight / size, stage);
        }
        let defect = current.gyp.dot(&defect);
        let mut error = for_error.solve(&defect);
        let mut size_of_error = rms(&error, &weights);
        if size_of_error > F::one() && careful {
            // What is stiff would spoil the estimate at the start and after a jump.
            error = for_error.solve(&(&defect - &current.gy.dot(&error)));
            size_of_error = rms(&error, &weights);
        }
        let factor = real::<F>(0.9) * size_of_error.max(real(1e-10)).powf(real(-0.25));
        if size_of_error.is_nan() || size_of_error > F::one() {
            trajectory.rejected += 1;
            careful = true;
            linearization = Some(current);
            let factor = if factor.is_nan() { real(0.2) } else { factor };
            h = interval.shorter(t, size, factor.max(real(0.2)))?;
            continue;
        }

        trajectory.accepted += 1;
        t = if last { interval.end } else { t + size };
        slope = Array1::zeros(n);
        for (weight, stage) in tableau.inverse[2].iter().zip(&stages) {
            slope.scaled_add(*weight / size, stage);
        }
        y = y_new;
        trajectory.t.push(t);
        trajectory.y.push(y.clone());
        trajectory.yp.push(slope.clone());
        previous = Some((size, stages));
        if last {
            trajectory.complete = true;
            break;
        }
        let limit = if careful { F::one() } else { real(8.0) };
        let first = trajectory.accepted == 1 && trajectory.rejected == 0;
        let factor = factor.min(if first { real(8.0) } else { limit });
        // A small increase is not worth the factorization.
        h = if factor > F::one() && factor < real(1.2) {
            size
        } else {
            size * factor
        };
        careful = false;
        if rate < real(1e-2) {
            linearization = Some(current);
        }
    }
    trajectory.n_eval = system.evaluations();
    Ok(trajectory)
}

fn factors<F: IntegrateFloat>(
    of: &Linearization<F>,
    h: F,
    tableau: &Tableau<F>,
) -> Option<(F, Lu<F>, Lu<F>)> {
    let n = of.gy.nrows();
    let mut matrix = Array2::zeros((3 * n, 3 * n));
    for i in 0..3 {
        for j in 0..3 {
            let mut block = &of.gyp * (tableau.inverse[i][j] / h);
            if i == j {
                block = block + &of.gy;
            }
            matrix
                .slice_mut(s![i * n..(i + 1) * n, j * n..(j + 1) * n])
                .assign(&block);
        }
    }
    let error = &of.gyp * (tableau.eigenvalue / h) + &of.gy;
    Some((h, Lu::new(matrix)?, Lu::new(error)?))
}

/// The polynomial of the last step, continued
fn extrapolated<F: IntegrateFloat>(
    previous: &Option<(F, Stages<F>)>,
    h: F,
    n: usize,
    tableau: &Tableau<F>,
) -> Stages<F> {
    let Some((last, stages)) = previous else {
        return std::array::from_fn(|_| Array1::zeros(n));
    };
    let c = tableau.c;
    std::array::from_fn(|i| {
        let weights = lagrange(&[F::zero(), c[0], c[1], c[2]], F::one() + c[i] * h / *last);
        let mut value = &stages[2] * (-F::one());
        for (weight, stage) in weights[1..].iter().zip(stages) {
            value.scaled_add(*weight, stage);
        }
        value
    })
}

/// The stages and the rate of convergence; nothing if the iteration does not converge
#[allow(clippy::too_many_arguments)]
fn solve_stages<F: IntegrateFloat>(
    system: &mut dyn ImplicitSystem<F>,
    t: F,
    y: &Array1<F>,
    h: F,
    mut stages: Stages<F>,
    lu: &Lu<F>,
    scale: &Array1<F>,
    tableau: &Tableau<F>,
    settings: &Settings<F>,
) -> IntegrateResult<Option<(Stages<F>, F)>> {
    let n = y.len();
    let mut contraction = Contraction::new(settings, 8);
    loop {
        let mut residual = Array1::zeros(3 * n);
        for i in 0..3 {
            let mut slope = Array1::zeros(n);
            for (weight, stage) in tableau.inverse[i].iter().zip(&stages) {
                slope.scaled_add(*weight / h, stage);
            }
            let part = system.residual(t + tableau.c[i] * h, &(y + &stages[i]), &slope)?;
            residual.slice_mut(s![i * n..(i + 1) * n]).assign(&part);
        }
        let change = lu.solve(&residual);
        let mut size = F::zero();
        for (i, stage) in stages.iter_mut().enumerate() {
            let part = change.slice(s![i * n..(i + 1) * n]).to_owned();
            size += rms(&part, scale).powi(2);
            stage.scaled_add(-F::one(), &part);
        }
        match contraction.note((size / real(3.0)).sqrt()) {
            None => {}
            Some(Newton::Converged(rate)) => return Ok(Some((stages, rate))),
            Some(Newton::Failed) => return Ok(None),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The stages of `t`, `t²` and `t³` give their slopes, and the last row is the rule with
    /// order 5.
    #[test]
    fn collocation() {
        let tableau = Tableau::<f64>::new();
        for (row, at) in tableau.inverse.iter().zip(tableau.c) {
            for power in 1..4 {
                let slope: f64 = row
                    .iter()
                    .zip(tableau.c)
                    .map(|(weight, c)| weight * c.powi(power))
                    .sum();
                assert!((slope - f64::from(power) * at.powi(power - 1)).abs() < 1e-13);
            }
        }
        // (A⁻¹)ᵀ b = last unit vector, as the method is stiffly accurate, and Σ bᵢcᵢᵖ = 1/(p + 1)
        let root = 6f64.sqrt();
        let b = [(16.0 - root) / 36.0, (16.0 + root) / 36.0, 1.0 / 9.0];
        for j in 0..3 {
            let sum: f64 = (0..3).map(|i| tableau.inverse[i][j] * b[i]).sum();
            assert!((sum - if j == 2 { 1.0 } else { 0.0 }).abs() < 1e-13);
        }
        for power in 0..5 {
            let sum: f64 = b
                .iter()
                .zip(tableau.c)
                .map(|(b, c)| b * c.powi(power))
                .sum();
            assert!((sum - 1.0 / f64::from(power + 1)).abs() < 1e-14);
        }
        // det(γI - A⁻¹) = 0
        let m: [[f64; 3]; 3] = std::array::from_fn(|i| {
            std::array::from_fn(|j| {
                let diagonal = if i == j { tableau.eigenvalue } else { 0.0 };
                diagonal - tableau.inverse[i][j]
            })
        });
        let determinant = m[0][0] * (m[1][1] * m[2][2] - m[1][2] * m[2][1])
            - m[0][1] * (m[1][0] * m[2][2] - m[1][2] * m[2][0])
            + m[0][2] * (m[1][0] * m[2][1] - m[1][1] * m[2][0]);
        assert!(determinant.abs() < 1e-11);
    }
}
