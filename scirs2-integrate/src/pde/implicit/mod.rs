//! Implicit methods for solving PDEs
//!
//! This module provides implementations of implicit time-stepping schemes for
//! solving partial differential equations (PDEs). Implicit methods are generally
//! more stable than explicit methods and can handle stiff problems more efficiently.
//!
//! ## Supported Methods
//!
//! * Crank-Nicolson method: A second-order implicit method that is A-stable
//! * Backward Euler method: A first-order fully implicit method that is L-stable
//! * Trapezoidal rule: A second-order implicit method
//! * Alternating Direction Implicit (ADI) method: An efficient operator splitting method for
//!   multi-dimensional problems

use scirs2_core::ndarray::{Array1, Array2};
use std::time::Instant;

use crate::pde::finite_difference::FiniteDifferenceScheme;
use crate::pde::grid_line::{time_steps, Line, LineSystem};
use crate::pde::{
    BoundaryCondition, BoundaryConditionType, BoundaryLocation, Domain, PDEError, PDEResult,
    PDESolution, PDESolverInfo,
};

/// Type alias for coefficient functions in PDEs
type CoefficientFunction = Box<dyn Fn(f64, f64, f64) -> f64 + Send + Sync>;

/// Type alias for initial condition function
type InitialCondition = Box<dyn Fn(f64) -> f64 + Send + Sync>;

// Re-export ADI implementation
mod adi;
pub use adi::{ADIResult, ADI2D};

/// Available implicit time-stepping schemes
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum ImplicitMethod {
    /// Backward Euler method (first-order, L-stable)
    BackwardEuler,

    /// Crank-Nicolson method (second-order, A-stable)
    CrankNicolson,

    /// Trapezoidal rule (second-order, A-stable)
    TrapezoidalRule,

    /// Alternating Direction Implicit method (efficient for multi-dimensional problems)
    ADI,
}

/// Options for implicit PDE solvers
#[derive(Debug, Clone)]
pub struct ImplicitOptions {
    /// Implicit time-stepping method to use
    pub method: ImplicitMethod,

    /// Relative tolerance for the equations of a time step
    pub tolerance: f64,

    /// Maximum number of iterations for the equations of a time step
    pub max_iterations: usize,

    /// Time step (0.01 if not given). It is shortened a little where the interval is no multiple.
    pub dt: Option<f64>,

    /// Without effect: the time steps are equal
    pub min_dt: Option<f64>,

    /// Without effect: the time steps are equal
    pub max_dt: Option<f64>,

    /// Save every n-th step and the last one (if None, all steps will be saved)
    pub save_every: Option<usize>,

    /// Print detailed progress information
    pub verbose: bool,
}

impl Default for ImplicitOptions {
    fn default() -> Self {
        ImplicitOptions {
            method: ImplicitMethod::CrankNicolson,
            tolerance: 1e-6,
            max_iterations: 100,
            dt: Some(0.01),
            min_dt: Some(1e-6),
            max_dt: Some(0.1),
            save_every: None,
            verbose: false,
        }
    }
}

/// Result of implicit method solution
pub struct ImplicitResult {
    /// Time points of the solution values
    pub t: Array1<f64>,

    /// Solution values, indexed as [time, space...]
    pub u: Vec<Array2<f64>>,

    /// Solver information
    pub info: Option<String>,

    /// Computation time
    pub computation_time: f64,

    /// Number of time steps
    pub num_steps: usize,

    /// Number of linear system solves
    pub num_linear_solves: usize,
}

/// Crank-Nicolson solver for 1D parabolic PDEs
///
/// Solves ∂u/∂t + v(x, t, u) ∂u/∂x = D(x, t, u) ∂²u/∂x² + f(x, t, u).
///
/// This solver uses the Crank-Nicolson method, which is a second-order
/// implicit method that is unconditionally stable for the heat equation.
pub struct CrankNicolson1D {
    /// Spatial domain
    domain: Domain,

    /// Time range [t_start, t_end]
    time_range: [f64; 2],

    /// Diffusion coefficient function D(x, t, u) for ∂²u/∂x²
    diffusion_coeff: CoefficientFunction,

    /// Speed v(x, t, u) of the advection
    advection_coeff: Option<CoefficientFunction>,

    /// Reaction term function f(x, t, u)
    reaction_term: Option<CoefficientFunction>,

    /// Initial condition function u(x, 0)
    initial_condition: InitialCondition,

    /// Boundary conditions
    boundary_conditions: Vec<BoundaryCondition<f64>>,

    /// Finite difference scheme for spatial discretization
    fd_scheme: FiniteDifferenceScheme,

    /// Solver options
    options: ImplicitOptions,
}

impl CrankNicolson1D {
    /// Create a new Crank-Nicolson solver for 1D parabolic PDEs
    pub fn new(
        domain: Domain,
        time_range: [f64; 2],
        diffusion_coeff: impl Fn(f64, f64, f64) -> f64 + Send + Sync + 'static,
        initial_condition: impl Fn(f64) -> f64 + Send + Sync + 'static,
        boundary_conditions: Vec<BoundaryCondition<f64>>,
        options: Option<ImplicitOptions>,
    ) -> PDEResult<Self> {
        // Validate the domain
        if domain.dimensions() != 1 {
            return Err(PDEError::DomainError(
                "Domain must be 1-dimensional for 1D Crank-Nicolson solver".to_string(),
            ));
        }

        // Validate time _range
        if time_range[0] >= time_range[1] {
            return Err(PDEError::DomainError(
                "Invalid time _range: start must be less than end".to_string(),
            ));
        }

        // Validate boundary _conditions
        if boundary_conditions.len() != 2 {
            return Err(PDEError::BoundaryConditions(
                "1D parabolic PDE requires exactly 2 boundary _conditions".to_string(),
            ));
        }

        // Ensure we have both lower and upper boundary _conditions
        let has_lower = boundary_conditions
            .iter()
            .any(|bc| bc.location == BoundaryLocation::Lower);
        let has_upper = boundary_conditions
            .iter()
            .any(|bc| bc.location == BoundaryLocation::Upper);

        if !has_lower || !has_upper {
            return Err(PDEError::BoundaryConditions(
                "1D parabolic PDE requires both lower and upper boundary _conditions".to_string(),
            ));
        }

        let mut options = options.unwrap_or_default();
        options.method = ImplicitMethod::CrankNicolson;

        Ok(CrankNicolson1D {
            domain,
            time_range,
            diffusion_coeff: Box::new(diffusion_coeff),
            advection_coeff: None,
            reaction_term: None,
            initial_condition: Box::new(initial_condition),
            boundary_conditions,
            fd_scheme: FiniteDifferenceScheme::CentralDifference,
            options,
        })
    }

    /// Add the advection term `v ∂u/∂x` on the side of `∂u/∂t`: a positive `v` moves the solution
    /// toward larger `x`.
    pub fn with_advection(
        mut self,
        advection_coeff: impl Fn(f64, f64, f64) -> f64 + Send + Sync + 'static,
    ) -> Self {
        self.advection_coeff = Some(Box::new(advection_coeff));
        self
    }

    /// Add the reaction term `f(x, t, u)` on the right-hand side
    pub fn with_reaction(
        mut self,
        reaction_term: impl Fn(f64, f64, f64) -> f64 + Send + Sync + 'static,
    ) -> Self {
        self.reaction_term = Some(Box::new(reaction_term));
        self
    }

    /// Set the finite difference scheme for spatial discretization
    ///
    /// `Upwind` is taken into account, for all others the differences are central.
    pub fn with_fd_scheme(mut self, scheme: FiniteDifferenceScheme) -> Self {
        self.fd_scheme = scheme;
        self
    }

    /// Solve the PDE using the Crank-Nicolson method
    pub fn solve(&self) -> PDEResult<ImplicitResult> {
        Stepper {
            line: Line::new(&self.domain, 0, &self.boundary_conditions)?,
            diffusion: &self.diffusion_coeff,
            speed: self.advection_coeff.as_ref(),
            source: self.reaction_term.as_ref(),
            implicit_part: 0.5,
            scheme: self.fd_scheme,
            options: &self.options,
        }
        .solve(self.time_range, &self.initial_condition)
    }
}

/// Backward Euler solver for 1D parabolic PDEs
///
/// Solves ∂u/∂t + v(x, t, u) ∂u/∂x = D(x, t, u) ∂²u/∂x² + f(x, t, u).
///
/// This solver uses the Backward Euler method, which is a first-order
/// fully implicit method that is L-stable and well-suited for stiff problems.
pub struct BackwardEuler1D {
    /// Spatial domain
    domain: Domain,

    /// Time range [t_start, t_end]
    time_range: [f64; 2],

    /// Diffusion coefficient function D(x, t, u) for ∂²u/∂x²
    diffusion_coeff: CoefficientFunction,

    /// Speed v(x, t, u) of the advection
    advection_coeff: Option<CoefficientFunction>,

    /// Reaction term function f(x, t, u)
    reaction_term: Option<CoefficientFunction>,

    /// Initial condition function u(x, 0)
    initial_condition: InitialCondition,

    /// Boundary conditions
    boundary_conditions: Vec<BoundaryCondition<f64>>,

    /// Finite difference scheme for spatial discretization
    fd_scheme: FiniteDifferenceScheme,

    /// Solver options
    options: ImplicitOptions,
}

impl BackwardEuler1D {
    /// Create a new Backward Euler solver for 1D parabolic PDEs
    pub fn new(
        domain: Domain,
        time_range: [f64; 2],
        diffusion_coeff: impl Fn(f64, f64, f64) -> f64 + Send + Sync + 'static,
        initial_condition: impl Fn(f64) -> f64 + Send + Sync + 'static,
        boundary_conditions: Vec<BoundaryCondition<f64>>,
        options: Option<ImplicitOptions>,
    ) -> PDEResult<Self> {
        // Validate the domain
        if domain.dimensions() != 1 {
            return Err(PDEError::DomainError(
                "Domain must be 1-dimensional for 1D Backward Euler solver".to_string(),
            ));
        }

        // Validate time _range
        if time_range[0] >= time_range[1] {
            return Err(PDEError::DomainError(
                "Invalid time _range: start must be less than end".to_string(),
            ));
        }

        // Validate boundary _conditions
        if boundary_conditions.len() != 2 {
            return Err(PDEError::BoundaryConditions(
                "1D parabolic PDE requires exactly 2 boundary _conditions".to_string(),
            ));
        }

        // Ensure we have both lower and upper boundary _conditions
        let has_lower = boundary_conditions
            .iter()
            .any(|bc| bc.location == BoundaryLocation::Lower);
        let has_upper = boundary_conditions
            .iter()
            .any(|bc| bc.location == BoundaryLocation::Upper);

        if !has_lower || !has_upper {
            return Err(PDEError::BoundaryConditions(
                "1D parabolic PDE requires both lower and upper boundary _conditions".to_string(),
            ));
        }

        let mut options = options.unwrap_or_default();
        options.method = ImplicitMethod::BackwardEuler;

        Ok(BackwardEuler1D {
            domain,
            time_range,
            diffusion_coeff: Box::new(diffusion_coeff),
            advection_coeff: None,
            reaction_term: None,
            initial_condition: Box::new(initial_condition),
            boundary_conditions,
            fd_scheme: FiniteDifferenceScheme::CentralDifference,
            options,
        })
    }

    /// Add the advection term `v ∂u/∂x` on the side of `∂u/∂t`: a positive `v` moves the solution
    /// toward larger `x`.
    pub fn with_advection(
        mut self,
        advection_coeff: impl Fn(f64, f64, f64) -> f64 + Send + Sync + 'static,
    ) -> Self {
        self.advection_coeff = Some(Box::new(advection_coeff));
        self
    }

    /// Add the reaction term `f(x, t, u)` on the right-hand side
    pub fn with_reaction(
        mut self,
        reaction_term: impl Fn(f64, f64, f64) -> f64 + Send + Sync + 'static,
    ) -> Self {
        self.reaction_term = Some(Box::new(reaction_term));
        self
    }

    /// Set the finite difference scheme for spatial discretization
    ///
    /// With `Upwind`, and where advection dominates diffusion on the scale of the grid, the
    /// advection is taken from the side where it comes from. All other differences are central.
    pub fn with_fd_scheme(mut self, scheme: FiniteDifferenceScheme) -> Self {
        self.fd_scheme = scheme;
        self
    }

    /// Solve the PDE using the Backward Euler method
    pub fn solve(&self) -> PDEResult<ImplicitResult> {
        Stepper {
            line: Line::new(&self.domain, 0, &self.boundary_conditions)?,
            diffusion: &self.diffusion_coeff,
            speed: self.advection_coeff.as_ref(),
            source: self.reaction_term.as_ref(),
            implicit_part: 1.0,
            scheme: self.fd_scheme,
            options: &self.options,
        }
        .solve(self.time_range, &self.initial_condition)
    }
}

/// The steps of both methods
struct Stepper<'a> {
    line: Line,
    diffusion: &'a CoefficientFunction,
    speed: Option<&'a CoefficientFunction>,
    source: Option<&'a CoefficientFunction>,
    /// 1/2 for the Crank-Nicolson and 1 for the backward Euler method
    implicit_part: f64,
    scheme: FiniteDifferenceScheme,
    options: &'a ImplicitOptions,
}

impl Stepper<'_> {
    fn solve(&self, time_range: [f64; 2], initial: &InitialCondition) -> PDEResult<ImplicitResult> {
        let start_time = Instant::now();
        let (num_steps, dt) = time_steps(time_range, self.options.dt.unwrap_or(0.01))?;
        let save_every = self.options.save_every.unwrap_or(1).max(1);
        let line = &self.line;
        let mut u: Vec<f64> = (0..line.len())
            .map(|i| line.fixed(i).unwrap_or_else(|| initial(line.points[i])))
            .collect();
        let column = |u: &[f64]| Array2::from_shape_fn((u.len(), 1), |(i, _)| u[i]);
        let (mut times, mut solutions) = (vec![time_range[0]], vec![column(&u)]);
        let mut num_linear_solves = 0;
        for step in 1..=num_steps {
            let before = time_range[0] + (step - 1) as f64 * dt;
            let t = if step == num_steps {
                time_range[1]
            } else {
                time_range[0] + step as f64 * dt
            };
            let (next, solves) = self.step(&u, before, t, dt)?;
            u = next;
            num_linear_solves += solves;
            if step % save_every == 0 || step == num_steps {
                times.push(t);
                solutions.push(column(&u));
            }
            if self.options.verbose && step % 10 == 0 {
                println!("Step {step}/{num_steps} completed, t = {t:.4}");
            }
        }
        Ok(ImplicitResult {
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

    fn coefficients(&self, i: usize, t: f64, u: f64) -> [f64; 2] {
        let x = self.line.points[i];
        [
            (self.diffusion)(x, t, u),
            self.speed.map_or(0.0, |v| v(x, t, u)),
        ]
    }

    /// Central differences let the solution oscillate where the advection dominates. That only
    /// matters for the backward Euler method, which has the order one anyway.
    fn is_upwind(&self, [diffusion, speed]: [f64; 2]) -> bool {
        self.scheme == FiniteDifferenceScheme::Upwind
            || self.implicit_part == 1.0 && speed.abs() * self.line.spacing > 2.0 * diffusion.abs()
    }

    /// The solution after a time step and the number of linear systems
    fn step(&self, u: &[f64], before: f64, t: f64, dt: f64) -> PDEResult<(Vec<f64>, usize)> {
        let line = &self.line;
        let (now, explicit) = (self.implicit_part * dt, (1.0 - self.implicit_part) * dt);
        let known: Vec<f64> = (0..u.len())
            .map(|i| {
                if explicit == 0.0 || line.fixed(i).is_some() {
                    return u[i];
                }
                let [diffusion, speed] = self.coefficients(i, before, u[i]);
                // What upwind differences add to the central ones acts like diffusion.
                let extra = if self.is_upwind([diffusion, speed]) {
                    speed.abs() * line.spacing / 2.0
                } else {
                    0.0
                };
                let source = self.source.map_or(0.0, |f| f(line.points[i], before, u[i]));
                let rate = line.transport(i, diffusion + extra, speed, |j| u[j]) + source;
                u[i] + explicit * rate
            })
            .collect();

        // Newton's method for the source term; the coefficients are those of the last iterate.
        let mut guess = u.to_vec();
        for iteration in 1..=self.options.max_iterations.max(2) {
            let mut system = LineSystem::new(line);
            for i in 0..u.len() {
                if let Some(value) = line.fixed(i) {
                    system.fix(i, value);
                    continue;
                }
                let at = guess[i];
                let coefficients = self.coefficients(i, t, at);
                let (source, slope) = self.source.map_or((0.0, 0.0), |f| {
                    let x = line.points[i];
                    let change = (at + f64::EPSILON.sqrt() * at.abs().max(1.0)) - at;
                    let source = f(x, t, at);
                    (source, (f(x, t, at + change) - source) / change)
                });
                system.implicit(
                    line,
                    i,
                    now,
                    coefficients,
                    self.is_upwind(coefficients),
                    -now * slope,
                    known[i] + now * (source - slope * at),
                );
            }
            let next = system.solve()?;
            let size = next.iter().fold(0.0f64, |m, v| m.max(v.abs()));
            let change = next
                .iter()
                .zip(&guess)
                .fold(0.0f64, |m, (a, b)| m.max((a - b).abs()));
            guess = next;
            if change <= (self.options.tolerance * 1e-3).max(1e-14) * size {
                return Ok((guess, iteration));
            }
        }
        Err(PDEError::ComputationError(format!(
            "The equations of the time step to t = {t} were not solved within {} iterations; try \
             a shorter step",
            self.options.max_iterations.max(2)
        )))
    }
}

/// Convert an ImplicitResult to a PDESolution
impl From<ImplicitResult> for PDESolution<f64> {
    fn from(result: ImplicitResult) -> Self {
        let mut grids = Vec::new();

        // Add time grid
        grids.push(result.t.clone());

        // Extract spatial grid from solution shape
        let nx = result.u[0].shape()[0];

        // Create spatial grid (we don't have the actual grid values, so use linspace)
        let x_grid = Array1::linspace(0.0, 1.0, nx);
        grids.push(x_grid);

        // Create solver info
        let info = PDESolverInfo {
            num_iterations: result.num_linear_solves,
            computation_time: result.computation_time,
            residual_norm: None,
            convergence_history: None,
            method: "Implicit Method".to_string(),
        };

        PDESolution {
            grids,
            values: result.u,
            error_estimate: None,
            info,
        }
    }
}
