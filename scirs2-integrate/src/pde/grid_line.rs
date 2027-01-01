//! Second-order differences on uniform grids with boundary conditions
//!
//! Shared by the method of lines and the implicit methods. All of them solve
//! `∂u/∂t + Σ vₖ ∂u/∂xₖ = Σ Dₖ ∂²u/∂xₖ² + f`.

use crate::pde::{
    BoundaryCondition, BoundaryConditionType, BoundaryLocation, Domain, PDEError, PDEResult,
};
use scirs2_core::ndarray::Array1;

/// What holds at one end of a line of grid points
#[derive(Debug, Clone, Copy, PartialEq)]
enum End {
    Value(f64),
    /// `∂u/∂x = constant + factor u`
    Slope {
        constant: f64,
        factor: f64,
    },
    /// The first and the last point are the same point.
    Periodic,
}

/// The value next to a grid point as `u[index] + own · u[i] + constant`
#[derive(Debug, Clone, Copy, PartialEq)]
pub(crate) struct Neighbour {
    pub index: usize,
    pub own: f64,
    pub constant: f64,
}

impl Neighbour {
    fn inner(index: usize) -> Self {
        Neighbour {
            index,
            own: 0.0,
            constant: 0.0,
        }
    }

    fn value(&self, own: f64, u: &impl Fn(usize) -> f64) -> f64 {
        u(self.index) + self.own * own + self.constant
    }
}

/// The grid points in one direction
#[derive(Debug, Clone)]
pub(crate) struct Line {
    pub points: Array1<f64>,
    pub spacing: f64,
    lower: End,
    upper: End,
}

impl Line {
    pub fn new(
        domain: &Domain,
        dimension: usize,
        conditions: &[BoundaryCondition<f64>],
    ) -> PDEResult<Self> {
        let points = domain.grid(dimension)?;
        if points.len() < 3 {
            return Err(PDEError::DomainError(
                "At least 3 grid points are necessary in each direction".to_string(),
            ));
        }
        let end =
            |location: BoundaryLocation| -> PDEResult<End> {
                let condition = conditions
                    .iter()
                    .find(|c| c.location == location && c.dimension == dimension)
                    .ok_or_else(|| {
                        PDEError::BoundaryConditions(format!(
                            "No condition for the {location:?} end of the dimension {dimension}"
                        ))
                    })?;
                Ok(match condition.bc_type {
                    BoundaryConditionType::Dirichlet => End::Value(condition.value),
                    BoundaryConditionType::Neumann => End::Slope {
                        constant: condition.value,
                        factor: 0.0,
                    },
                    BoundaryConditionType::Robin => match condition.coefficients {
                        Some([a, b, c]) if b != 0.0 => End::Slope {
                            constant: c / b,
                            factor: -a / b,
                        },
                        Some([a, _, c]) if a != 0.0 => End::Value(c / a),
                        _ => return Err(PDEError::BoundaryConditions(
                            "A Robin condition needs coefficients [a, b, c] with a or b not zero"
                                .to_string(),
                        )),
                    },
                    BoundaryConditionType::Periodic => End::Periodic,
                })
            };
        let (lower, upper) = (end(BoundaryLocation::Lower)?, end(BoundaryLocation::Upper)?);
        if (lower == End::Periodic) != (upper == End::Periodic) {
            return Err(PDEError::BoundaryConditions(format!(
                "Only one end of the dimension {dimension} is periodic"
            )));
        }
        Ok(Line {
            spacing: domain.grid_spacing(dimension)?,
            points,
            lower,
            upper,
        })
    }

    pub fn len(&self) -> usize {
        self.points.len()
    }

    pub fn is_periodic(&self) -> bool {
        self.lower == End::Periodic
    }

    /// The value that a boundary condition gives to the point
    pub fn fixed(&self, i: usize) -> Option<f64> {
        match (i, self.lower, self.upper) {
            (0, End::Value(value), _) => Some(value),
            (i, _, End::Value(value)) if i + 1 == self.len() => Some(value),
            _ => None,
        }
    }

    /// The points below and above, where those outside follow from central differences for the
    /// boundary condition
    pub fn neighbours(&self, i: usize) -> [Neighbour; 2] {
        let n = self.len();
        let outside = |inner: usize, constant: f64, factor: f64, side: f64| Neighbour {
            index: inner,
            own: side * 2.0 * self.spacing * factor,
            constant: side * 2.0 * self.spacing * constant,
        };
        let below = match (i, self.lower) {
            (0, End::Periodic) => Neighbour::inner(n - 2),
            (0, End::Slope { constant, factor }) => outside(1, constant, factor, -1.0),
            (0, End::Value(_)) => Neighbour::inner(1),
            _ => Neighbour::inner(i - 1),
        };
        let above = match (i + 1 == n, self.upper) {
            (true, End::Periodic) => Neighbour::inner(1),
            (true, End::Slope { constant, factor }) => outside(n - 2, constant, factor, 1.0),
            (true, End::Value(_)) => Neighbour::inner(n - 2),
            _ => Neighbour::inner(i + 1),
        };
        [below, above]
    }

    /// `D ∂²u/∂x² - v ∂u/∂x` at a point that is not fixed
    pub fn transport(&self, i: usize, diffusion: f64, speed: f64, u: impl Fn(usize) -> f64) -> f64 {
        let own = u(i);
        let [below, above] = self.neighbours(i).map(|side| side.value(own, &u));
        let h = self.spacing;
        diffusion * ((above - own) - (own - below)) / (h * h) - speed * (above - below) / (2.0 * h)
    }
}

/// A coefficient at the point `[x, y, z]`, the time and the value there
pub(crate) type Coefficient<'a> = Box<dyn Fn([f64; 3], f64, f64) -> f64 + 'a>;

/// The equation on a grid of one to three dimensions, where the first one varies fastest
pub(crate) struct Equation<'a> {
    pub lines: Vec<Line>,
    pub diffusion: Vec<Coefficient<'a>>,
    /// Empty without advection
    pub speed: Vec<Coefficient<'a>>,
    pub source: Option<Coefficient<'a>>,
}

impl Equation<'_> {
    pub fn size(&self) -> usize {
        self.lines.iter().map(Line::len).product()
    }

    fn for_each_point(&self, mut visit: impl FnMut(usize, [usize; 3], [f64; 3])) {
        for flat in 0..self.size() {
            let mut rest = flat;
            let (mut index, mut point) = ([0; 3], [0.0; 3]);
            for (k, line) in self.lines.iter().enumerate() {
                index[k] = rest % line.len();
                rest /= line.len();
                point[k] = line.points[index[k]];
            }
            visit(flat, index, point);
        }
    }

    fn fixed(&self, index: &[usize; 3]) -> Option<f64> {
        let mut values = self.lines.iter().zip(index);
        values.find_map(|(line, i)| line.fixed(*i))
    }

    /// The initial values, where the boundary conditions count more than the given function
    pub fn initial(&self, values: impl Fn([f64; 3]) -> f64) -> Array1<f64> {
        let mut u = Array1::zeros(self.size());
        self.for_each_point(|flat, index, point| {
            u[flat] = self.fixed(&index).unwrap_or_else(|| values(point));
        });
        u
    }

    /// `∂u/∂t`; zero where a boundary condition gives the value
    pub fn rate(&self, t: f64, u: &[f64]) -> Array1<f64> {
        let mut rate = Array1::zeros(self.size());
        self.for_each_point(|flat, index, point| {
            if self.fixed(&index).is_some() {
                return;
            }
            let own = u[flat];
            let mut sum = self.source.as_ref().map_or(0.0, |f| f(point, t, own));
            let mut stride = 1;
            for (k, line) in self.lines.iter().enumerate() {
                let start = flat - index[k] * stride;
                let diffusion = self.diffusion[k](point, t, own);
                let speed = self.speed.get(k).map_or(0.0, |v| v(point, t, own));
                sum += line.transport(index[k], diffusion, speed, |i| u[start + i * stride]);
                stride *= line.len();
            }
            rate[flat] = sum;
        });
        rate
    }
}

/// A system whose row `i` holds the unknowns `i - 1`, `i` and `i + 1`, and for a periodic line
/// also that from the other end
#[derive(Debug, Clone)]
pub(crate) struct LineSystem {
    below: Vec<f64>,
    diagonal: Vec<f64>,
    above: Vec<f64>,
    right: Vec<f64>,
    periodic: bool,
}

impl LineSystem {
    pub fn new(line: &Line) -> Self {
        let n = line.len();
        LineSystem {
            below: vec![0.0; n],
            diagonal: vec![1.0; n],
            above: vec![0.0; n],
            right: vec![0.0; n],
            periodic: line.is_periodic(),
        }
    }

    pub fn fix(&mut self, i: usize, value: f64) {
        (self.below[i], self.above[i]) = (0.0, 0.0);
        (self.diagonal[i], self.right[i]) = (1.0, value);
    }

    /// Row `i`: `(1 + decay) uᵢ - step (D ∂²u/∂x² - v ∂u/∂x)ᵢ = right`
    ///
    /// With `upwind`, the advection is taken from the side where it comes from.
    #[allow(clippy::too_many_arguments)]
    pub fn implicit(
        &mut self,
        line: &Line,
        i: usize,
        step: f64,
        [diffusion, speed]: [f64; 2],
        upwind: bool,
        decay: f64,
        right: f64,
    ) {
        let h = line.spacing;
        let spread = step * diffusion / (h * h);
        let [from_below, from_above] = if upwind {
            [step * speed.max(0.0) / h, step * (-speed).max(0.0) / h]
        } else {
            [step * speed / (2.0 * h), -step * speed / (2.0 * h)]
        };
        let weights = [spread + from_below, spread + from_above];
        self.diagonal[i] = 1.0 + decay + weights[0] + weights[1];
        self.right[i] = right;
        (self.below[i], self.above[i]) = (0.0, 0.0);
        for (side, weight) in line.neighbours(i).iter().zip(weights) {
            self.diagonal[i] -= weight * side.own;
            self.right[i] += weight * side.constant;
            // Both may be the same point at a boundary.
            let wraps = self.periodic && (i == 0 || i + 1 == line.len());
            let is_below = if wraps {
                side.index != 1
            } else {
                side.index < i
            };
            if is_below {
                self.below[i] -= weight;
            } else {
                self.above[i] -= weight;
            }
        }
    }

    pub fn solve(&self) -> PDEResult<Vec<f64>> {
        let solution = if self.periodic {
            self.solve_cyclic()
        } else {
            let (below, above) = (&self.below, &self.above);
            eliminate(below, &self.diagonal, above, &self.right)
        };
        if solution.iter().all(|v| v.is_finite()) {
            Ok(solution)
        } else {
            Err(PDEError::ComputationError(
                "The linear system of a time step is singular or its data are not finite"
                    .to_string(),
            ))
        }
    }

    /// The last point repeats the first one. The corner entries are a correction of rank one
    /// (Sherman & Morrison).
    fn solve_cyclic(&self) -> Vec<f64> {
        let m = self.diagonal.len() - 1;
        let (corner, other) = (self.below[0], self.above[m - 1]);
        let mut solution = if m == 2 {
            // Both neighbours are the same point.
            let (a, b) = (self.diagonal[0], self.above[0] + corner);
            let (c, d) = (self.below[1] + other, self.diagonal[1]);
            let determinant = a * d - b * c;
            vec![
                (d * self.right[0] - b * self.right[1]) / determinant,
                (a * self.right[1] - c * self.right[0]) / determinant,
            ]
        } else {
            let gamma = -self.diagonal[0];
            let mut diagonal = self.diagonal[..m].to_vec();
            diagonal[0] -= gamma;
            diagonal[m - 1] -= corner * other / gamma;
            let mut unit = vec![0.0; m];
            (unit[0], unit[m - 1]) = (gamma, other);
            let solve =
                |right: &[f64]| eliminate(&self.below[..m], &diagonal, &self.above[..m], right);
            let (x, z) = (solve(&self.right[..m]), solve(&unit));
            let ratio = corner / gamma;
            let factor = (x[0] + ratio * x[m - 1]) / (1.0 + z[0] + ratio * z[m - 1]);
            x.iter().zip(&z).map(|(x, z)| x - factor * z).collect()
        };
        solution.push(solution[0]);
        solution
    }
}

/// Gaussian elimination for a tridiagonal matrix whose diagonal dominates
fn eliminate(below: &[f64], diagonal: &[f64], above: &[f64], right: &[f64]) -> Vec<f64> {
    let n = diagonal.len();
    let (mut pivots, mut x) = (diagonal.to_vec(), right.to_vec());
    for i in 1..n {
        let factor = below[i] / pivots[i - 1];
        pivots[i] -= factor * above[i - 1];
        x[i] -= factor * x[i - 1];
    }
    for i in (0..n).rev() {
        let next = if i + 1 < n { above[i] * x[i + 1] } else { 0.0 };
        x[i] = (x[i] - next) / pivots[i];
    }
    x
}

/// Number and size of the time steps that end at the end of the interval and are not longer than
/// asked for
pub(crate) fn time_steps([start, end]: [f64; 2], wanted: f64) -> PDEResult<(usize, f64)> {
    if !(wanted > 0.0 && wanted.is_finite()) {
        return Err(PDEError::Other(format!(
            "The time step has to be positive, not {wanted}"
        )));
    }
    let number = ((end - start) / wanted * (1.0 - 1e-12)).ceil().max(1.0);
    Ok((number as usize, (end - start) / number))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn line(n: usize, kinds: [BoundaryConditionType; 2], values: [[f64; 3]; 2]) -> Line {
        let domain = Domain::new(vec![0.5..2.0], vec![n]).expect("a domain");
        let conditions: Vec<_> = [BoundaryLocation::Lower, BoundaryLocation::Upper]
            .into_iter()
            .zip(kinds)
            .zip(values)
            .map(|((location, bc_type), values)| BoundaryCondition {
                bc_type,
                location,
                dimension: 0,
                value: values[2],
                coefficients: Some(values),
            })
            .collect();
        Line::new(&domain, 0, &conditions).expect("a line")
    }

    /// `1 - step L` from `implicit` undoes what `transport` gives, for every kind of boundary.
    #[test]
    fn implicit_rows_match_the_differences() {
        use BoundaryConditionType::{Dirichlet, Neumann, Periodic, Robin};
        for kinds in [
            [Dirichlet, Neumann],
            [Neumann, Robin],
            [Robin, Dirichlet],
            [Periodic, Periodic],
        ] {
            for n in 3..9 {
                let line = line(n, kinds, [[1.5, -0.7, 0.3], [0.4, 0.9, -1.2]]);
                let mut u: Vec<f64> = (0..n).map(|i| (1.0 + i as f64).sin()).collect();
                if line.is_periodic() {
                    u[n - 1] = u[0];
                }
                let mut system = LineSystem::new(&line);
                let step = 0.013;
                for i in 0..n {
                    // The first and the last point of a periodic line have the same equation.
                    let k = if line.is_periodic() { i % (n - 1) } else { i } as f64;
                    let (d, v) = (1.0 + 0.1 * k, 2.0 - k);
                    if line.fixed(i).is_some() {
                        system.fix(i, u[i]);
                    } else {
                        let right = 1.1 * u[i] - step * line.transport(i, d, v, |j| u[j]);
                        system.implicit(&line, i, step, [d, v], false, 0.1, right);
                    }
                }
                let solution = system.solve().expect("regular");
                let error: f64 = solution.iter().zip(&u).map(|(a, b)| (a - b).abs()).sum();
                assert!(error < 1e-13 * n as f64, "{kinds:?}, {n}: {error:e}");
            }
        }
    }

    #[test]
    fn steps_end_at_the_end() {
        for (span, wanted, number) in [
            ([0.0, 1.0], 0.1, 10),
            ([0.0, 0.3], 0.1, 3),
            ([0.0, 1.0], 0.3, 4),
            ([2.0, 2.1], 5.0, 1),
        ] {
            let (found, step) = time_steps(span, wanted).expect("steps");
            assert_eq!(found, number);
            assert!((span[0] + step * found as f64 - span[1]).abs() < 1e-15);
        }
        assert!(time_steps([0.0, 1.0], 0.0).is_err());
        assert!(time_steps([0.0, 1.0], f64::NAN).is_err());
    }
}
