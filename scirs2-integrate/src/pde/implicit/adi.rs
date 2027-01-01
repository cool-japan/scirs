//! Alternating Direction Implicit (ADI) methods for 2D and 3D PDEs
//!
//! This module provides implementations of ADI methods for solving
//! two-dimensional and three-dimensional partial differential equations.
//! ADI methods split multi-dimensional problems into sequences of one-dimensional
//! problems, making them computationally efficient.

use scirs2_core::ndarray::{Array1, Array2, Array3};
use std::time::Instant;

use super::ImplicitOptions;
use crate::pde::finite_difference::FiniteDifferenceScheme;
use crate::pde::grid_line::{time_steps, Line, LineSystem};
use crate::pde::{
    BoundaryCondition, BoundaryConditionType, BoundaryLocation, Domain, PDEError, PDEResult,
    PDESolution, PDESolverInfo,
};

/// Type alias for 2D coefficient function taking (x, y, t, u) and returning a value
type CoeffFn2D = Box<dyn Fn(f64, f64, f64, f64) -> f64 + Send + Sync>;

/// Result of ADI method solution
pub struct ADIResult {
    /// Time points of the solution values
    pub t: Array1<f64>,

    /// Solution values, indexed as [time, x, y]
    pub u: Vec<Array3<f64>>,

    /// Solver information
    pub info: Option<String>,

    /// Computation time
    pub computation_time: f64,

    /// Number of time steps
    pub num_steps: usize,

    /// Number of linear system solves
    pub num_linear_solves: usize,
}

/// ADI solver for 2D parabolic PDEs
///
/// This solver implements the Peaceman-Rachford ADI method for solving
/// two-dimensional parabolic PDEs of the form:
/// ∂u/∂t + vx ∂u/∂x + vy ∂u/∂y = Dx ∂²u/∂x² + Dy ∂²u/∂y² + f
/// where the coefficients and f are functions of (x, y, t, u)
pub struct ADI2D {
    /// Spatial domain
    domain: Domain,

    /// Time range [t_start, t_end]
    time_range: [f64; 2],

    /// Diffusion coefficient function in x-direction: Dx(x, y, t, u)
    diffusion_x: CoeffFn2D,

    /// Diffusion coefficient function in y-direction: Dy(x, y, t, u)
    diffusion_y: CoeffFn2D,

    /// Advection coefficient function in x-direction: vx(x, y, t, u)
    advection_x: Option<CoeffFn2D>,

    /// Advection coefficient function in y-direction: vy(x, y, t, u)
    advection_y: Option<CoeffFn2D>,

    /// Reaction term function: f(x, y, t, u)
    reaction_term: Option<CoeffFn2D>,

    /// Initial condition function: u(x, y, 0)
    initial_condition: Box<dyn Fn(f64, f64) -> f64 + Send + Sync>,

    /// Boundary conditions
    boundary_conditions: Vec<BoundaryCondition<f64>>,

    /// Finite difference scheme for spatial discretization
    fd_scheme: FiniteDifferenceScheme,

    /// Solver options
    options: ImplicitOptions,
}

impl ADI2D {
    /// Create a new ADI solver for 2D parabolic PDEs
    pub fn new(
        domain: Domain,
        time_range: [f64; 2],
        diffusion_x: impl Fn(f64, f64, f64, f64) -> f64 + Send + Sync + 'static,
        diffusion_y: impl Fn(f64, f64, f64, f64) -> f64 + Send + Sync + 'static,
        initial_condition: impl Fn(f64, f64) -> f64 + Send + Sync + 'static,
        boundary_conditions: Vec<BoundaryCondition<f64>>,
        options: Option<ImplicitOptions>,
    ) -> PDEResult<Self> {
        // Validate the domain
        if domain.dimensions() != 2 {
            return Err(PDEError::DomainError(
                "Domain must be 2-dimensional for 2D ADI solver".to_string(),
            ));
        }

        // Validate time _range
        if time_range[0] >= time_range[1] {
            return Err(PDEError::DomainError(
                "Invalid time _range: start must be less than end".to_string(),
            ));
        }

        // Validate boundary _conditions
        if boundary_conditions.len() != 4 {
            return Err(PDEError::BoundaryConditions(
                "2D parabolic PDE requires exactly 4 boundary _conditions".to_string(),
            ));
        }

        // Ensure we have boundary _conditions for all four boundaries
        let has_lower_x = boundary_conditions
            .iter()
            .any(|bc| bc.location == BoundaryLocation::Lower && bc.dimension == 0);
        let has_upper_x = boundary_conditions
            .iter()
            .any(|bc| bc.location == BoundaryLocation::Upper && bc.dimension == 0);
        let has_lower_y = boundary_conditions
            .iter()
            .any(|bc| bc.location == BoundaryLocation::Lower && bc.dimension == 1);
        let has_upper_y = boundary_conditions
            .iter()
            .any(|bc| bc.location == BoundaryLocation::Upper && bc.dimension == 1);

        if !has_lower_x || !has_upper_x || !has_lower_y || !has_upper_y {
            return Err(PDEError::BoundaryConditions(
                "2D parabolic PDE requires boundary _conditions for all four sides".to_string(),
            ));
        }

        // Use default options if none provided
        let options = options.unwrap_or_default();

        Ok(ADI2D {
            domain,
            time_range,
            diffusion_x: Box::new(diffusion_x),
            diffusion_y: Box::new(diffusion_y),
            advection_x: None,
            advection_y: None,
            reaction_term: None,
            initial_condition: Box::new(initial_condition),
            boundary_conditions,
            fd_scheme: FiniteDifferenceScheme::CentralDifference,
            options,
        })
    }

    /// Add advection terms to the PDE
    pub fn with_advection(
        mut self,
        advection_x: impl Fn(f64, f64, f64, f64) -> f64 + Send + Sync + 'static,
        advection_y: impl Fn(f64, f64, f64, f64) -> f64 + Send + Sync + 'static,
    ) -> Self {
        self.advection_x = Some(Box::new(advection_x));
        self.advection_y = Some(Box::new(advection_y));
        self
    }

    /// Add a reaction term to the PDE
    pub fn with_reaction(
        mut self,
        reaction_term: impl Fn(f64, f64, f64, f64) -> f64 + Send + Sync + 'static,
    ) -> Self {
        self.reaction_term = Some(Box::new(reaction_term));
        self
    }

    /// Set the finite difference scheme for spatial discretization
    ///
    /// Without effect: the differences are always central.
    pub fn with_fd_scheme(mut self, scheme: FiniteDifferenceScheme) -> Self {
        self.fd_scheme = scheme;
        self
    }

    /// Solve the PDE using the Peaceman-Rachford ADI method
    pub fn solve(&self) -> PDEResult<ADIResult> {
        let start_time = Instant::now();
        let lines = [
            Line::new(&self.domain, 0, &self.boundary_conditions)?,
            Line::new(&self.domain, 1, &self.boundary_conditions)?,
        ];
        let shape = (lines[0].len(), lines[1].len());
        let (num_steps, dt) = time_steps(self.time_range, self.options.dt.unwrap_or(0.01))?;
        let save_every = self.options.save_every.unwrap_or(1).max(1);
        let fixed = Array2::from_shape_fn(shape, |(i, j)| {
            lines[0].fixed(i).or_else(|| lines[1].fixed(j))
        });
        let mut u = Array2::from_shape_fn(shape, |(i, j)| {
            fixed[[i, j]]
                .unwrap_or_else(|| (self.initial_condition)(lines[0].points[i], lines[1].points[j]))
        });
        let (mut times, mut solutions) = (vec![self.time_range[0]], vec![layer(&u)]);
        let mut num_linear_solves = 0;
        for step in 1..=num_steps {
            let t = self.time_range[0] + (step as f64 - 0.5) * dt;
            let (next, solves) = self.step(&lines, &fixed, &u, t, dt)?;
            u = next;
            num_linear_solves += solves;
            let t = if step == num_steps {
                self.time_range[1]
            } else {
                self.time_range[0] + step as f64 * dt
            };
            if step % save_every == 0 || step == num_steps {
                times.push(t);
                solutions.push(layer(&u));
            }
            if self.options.verbose && step % 10 == 0 {
                println!("Step {step}/{num_steps} completed, t = {t:.4}");
            }
        }
        Ok(ADIResult {
            t: times.into(),
            u: solutions,
            info: Some(format!(
                "Time steps: {num_steps}, Linear system solves: {num_linear_solves}"
            )),
            computation_time: start_time.elapsed().as_secs_f64(),
            num_steps,
            num_linear_solves,
        })
    }

    /// The coefficients for the state `u` at each point
    fn coefficients(&self, lines: &[Line; 2], t: f64, u: &Array2<f64>) -> Array2<Coefficients> {
        let speed = |v: &Option<CoeffFn2D>, x, y, u| v.as_ref().map_or(0.0, |v| v(x, y, t, u));
        Array2::from_shape_fn(u.dim(), |(i, j)| {
            let (x, y, u) = (lines[0].points[i], lines[1].points[j], u[[i, j]]);
            Coefficients {
                along: [
                    [
                        (self.diffusion_x)(x, y, t, u),
                        speed(&self.advection_x, x, y, u),
                    ],
                    [
                        (self.diffusion_y)(x, y, t, u),
                        speed(&self.advection_y, x, y, u),
                    ],
                ],
                source: speed(&self.reaction_term, x, y, u),
            }
        })
    }

    /// The solution after the time step around `t`, and the number of linear systems
    ///
    /// The coefficients belong to the middle of the step, where the state is the mean of that
    /// before and after it. If they depend on the state, the step is repeated until it does not
    /// change any more.
    fn step(
        &self,
        lines: &[Line; 2],
        fixed: &Array2<Option<f64>>,
        u: &Array2<f64>,
        t: f64,
        dt: f64,
    ) -> PDEResult<(Array2<f64>, usize)> {
        let mut coefficients = self.coefficients(lines, t, u);
        let mut last: Option<Array2<f64>> = None;
        let limit = self.options.max_iterations.max(2);
        let mut solves = 0;
        for _ in 0..limit {
            let half = half_step(lines, fixed, &coefficients, u, 0, dt)?;
            let next = half_step(lines, fixed, &coefficients, &half, 1, dt)?;
            solves += u.nrows() + u.ncols();
            let middle = (u + &next) * 0.5;
            let renewed = self.coefficients(lines, t, &middle);
            let size = next.iter().fold(0.0f64, |m, v| m.max(v.abs()));
            let settled = last.is_some_and(|last| {
                let change = last
                    .iter()
                    .zip(&next)
                    .fold(0.0f64, |m, (a, b)| m.max((a - b).abs()));
                change <= (self.options.tolerance * 1e-3).max(1e-14) * size
            });
            if settled || renewed == coefficients {
                return Ok((next, solves));
            }
            coefficients = renewed;
            last = Some(next);
        }
        Err(PDEError::ComputationError(format!(
            "The time step around t = {t} did not settle within {limit} repetitions; try a \
             shorter step"
        )))
    }
}

/// Diffusion and speed along x and y, and the reaction term
#[derive(Debug, Clone, Copy, PartialEq)]
struct Coefficients {
    along: [[f64; 2]; 2],
    source: f64,
}

fn layer(u: &Array2<f64>) -> Array3<f64> {
    u.clone().insert_axis(scirs2_core::ndarray::Axis(2))
}

/// Half a step that is implicit in the direction `axis` and explicit in the other one
/// (Peaceman & Rachford, J. Soc. Ind. Appl. Math. 3, 1955)
fn half_step(
    lines: &[Line; 2],
    fixed: &Array2<Option<f64>>,
    coefficients: &Array2<Coefficients>,
    u: &Array2<f64>,
    axis: usize,
    dt: f64,
) -> PDEResult<Array2<f64>> {
    let (line, other) = (&lines[axis], &lines[1 - axis]);
    let place = |i: usize, k: usize| if axis == 0 { [i, k] } else { [k, i] };
    let mut next = u.clone();
    for k in 0..other.len() {
        let mut system = LineSystem::new(line);
        for i in 0..line.len() {
            let at = place(i, k);
            if let Some(value) = fixed[at] {
                system.fix(i, value);
                continue;
            }
            let Coefficients { along, source } = coefficients[at];
            let [diffusion, speed] = along[1 - axis];
            let explicit = other.transport(k, diffusion, speed, |m| u[place(i, m)]);
            let right = u[at] + 0.5 * dt * (explicit + source);
            system.implicit(line, i, 0.5 * dt, along[axis], false, 0.0, right);
        }
        for (i, value) in system.solve()?.into_iter().enumerate() {
            next[place(i, k)] = value;
        }
    }
    Ok(next)
}

/// Convert an ADIResult to a PDESolution
impl From<ADIResult> for PDESolution<f64> {
    fn from(result: ADIResult) -> Self {
        let mut grids = Vec::new();

        // Add time grid
        grids.push(result.t.clone());

        // Extract spatial grids from solution shape
        let nx = result.u[0].shape()[0];
        let ny = result.u[0].shape()[1];

        // Create spatial grids (we don't have the actual grid values, so use linspace)
        let x_grid = Array1::linspace(0.0, 1.0, nx);
        let y_grid = Array1::linspace(0.0, 1.0, ny);

        grids.push(x_grid);
        grids.push(y_grid);

        // Convert 3D arrays to 2D arrays for PDESolution format
        let mut values = Vec::new();
        for u3d in result.u {
            let mut u2d = Array2::zeros((nx, ny));
            for i in 0..nx {
                for j in 0..ny {
                    u2d[[i, j]] = u3d[[i, j, 0]];
                }
            }
            values.push(u2d);
        }

        // Create solver info
        let info = PDESolverInfo {
            num_iterations: result.num_linear_solves,
            computation_time: result.computation_time,
            residual_norm: None,
            convergence_history: None,
            method: "ADI Method".to_string(),
        };

        PDESolution {
            grids,
            values,
            error_estimate: None,
            info,
        }
    }
}
