//! Method of Lines (MOL) approach for solving PDEs
//!
//! The Method of Lines transforms PDEs into systems of ODEs by discretizing
//! all but one dimension (typically space), leaving a system of ODEs in the
//! remaining dimension (typically time).
//!
//! This approach allows using well-established ODE solvers for time integration
//! after the spatial discretization is performed.
//!
//! ## Supported PDE Types and Dimensions
//!
//! - 1D Parabolic PDEs (heat equation, advection-diffusion)
//! - 2D Parabolic PDEs (2D heat equation, 2D advection-diffusion)
//! - 3D Parabolic PDEs (3D heat equation, 3D advection-diffusion)
//! - 1D Hyperbolic PDEs (wave equation)

pub mod mod2d;
pub use mod2d::{MOL2DResult, MOLParabolicSolver2D};

pub mod mod3d;
pub use mod3d::{MOL3DResult, MOLParabolicSolver3D};

pub mod hyperbolic;
pub use hyperbolic::{MOLHyperbolicResult, MOLWaveEquation1D};

use scirs2_core::ndarray::{Array1, Array2, ArrayView1};
use std::sync::Arc;
use std::time::Instant;

use crate::ode::{solve_ivp, ODEMethod, ODEOptions, ODEResult};
use crate::pde::finite_difference::FiniteDifferenceScheme;
use crate::pde::grid_line::{Coefficient, Equation, Line};
use crate::pde::{BoundaryCondition, Domain, PDEError, PDEResult, PDESolution, PDESolverInfo};

/// Type alias for 1D coefficient function taking (x, t, u) and returning a value
type CoeffFn1D = Arc<dyn Fn(f64, f64, f64) -> f64 + Send + Sync>;

/// Options for the Method of Lines PDE solver
#[derive(Debug, Clone)]
pub struct MOLOptions {
    /// ODE solver method to use for time integration
    pub ode_method: ODEMethod,

    /// Absolute tolerance for the ODE solver
    pub atol: f64,

    /// Relative tolerance for the ODE solver
    pub rtol: f64,

    /// Maximum number of ODE steps (a million if not given)
    pub max_steps: Option<usize>,

    /// Print detailed progress information
    pub verbose: bool,
}

impl Default for MOLOptions {
    fn default() -> Self {
        MOLOptions {
            ode_method: ODEMethod::RK45,
            atol: 1e-6,
            rtol: 1e-3,
            max_steps: None,
            verbose: false,
        }
    }
}

/// Result of method of lines solution
pub struct MOLResult {
    /// Time points
    pub t: Array1<f64>,

    /// Solution values, indexed as [time, space, variable]
    pub u: Vec<Array2<f64>>,

    /// ODE solver information
    pub ode_info: Option<String>,

    /// Computation time
    pub computation_time: f64,
}

/// Method of Lines solver for 1D parabolic PDEs (e.g., heat equation)
///
/// Solves equations of the form: ∂u/∂t + v(x, t, u) ∂u/∂x = D(x, t, u) ∂²u/∂x² + f(x, t, u)
#[derive(Clone)]
pub struct MOLParabolicSolver1D {
    /// Spatial domain
    domain: Domain,

    /// Time range [t_start, t_end]
    time_range: [f64; 2],

    /// Diffusion coefficient function D(x, t, u) for ∂²u/∂x²
    diffusion_coeff: CoeffFn1D,

    /// Speed v(x, t, u) of the advection
    advection_coeff: Option<CoeffFn1D>,

    /// Reaction term function f(x, t, u)
    reaction_term: Option<CoeffFn1D>,

    /// Initial condition function u(x, 0)
    initial_condition: Arc<dyn Fn(f64) -> f64 + Send + Sync>,

    /// Boundary conditions
    boundary_conditions: Vec<BoundaryCondition<f64>>,

    /// Finite difference scheme for spatial discretization
    fd_scheme: FiniteDifferenceScheme,

    /// Solver options
    options: MOLOptions,
}

impl MOLParabolicSolver1D {
    /// Create a new Method of Lines solver for 1D parabolic PDEs
    pub fn new(
        domain: Domain,
        time_range: [f64; 2],
        diffusion_coeff: impl Fn(f64, f64, f64) -> f64 + Send + Sync + 'static,
        initial_condition: impl Fn(f64) -> f64 + Send + Sync + 'static,
        boundary_conditions: Vec<BoundaryCondition<f64>>,
        options: Option<MOLOptions>,
    ) -> PDEResult<Self> {
        // Validate the domain
        if domain.dimensions() != 1 {
            return Err(PDEError::DomainError(
                "Domain must be 1-dimensional for 1D parabolic solver".to_string(),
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
            .any(|bc| bc.location == crate::pde::BoundaryLocation::Lower);
        let has_upper = boundary_conditions
            .iter()
            .any(|bc| bc.location == crate::pde::BoundaryLocation::Upper);

        if !has_lower || !has_upper {
            return Err(PDEError::BoundaryConditions(
                "1D parabolic PDE requires both lower and upper boundary _conditions".to_string(),
            ));
        }

        Ok(MOLParabolicSolver1D {
            domain,
            time_range,
            diffusion_coeff: Arc::new(diffusion_coeff),
            advection_coeff: None,
            reaction_term: None,
            initial_condition: Arc::new(initial_condition),
            boundary_conditions,
            fd_scheme: FiniteDifferenceScheme::CentralDifference,
            options: options.unwrap_or_default(),
        })
    }

    /// Add the advection term `v ∂u/∂x` on the side of `∂u/∂t`: a positive `v` moves the solution
    /// toward larger `x`.
    pub fn with_advection(
        mut self,
        advection_coeff: impl Fn(f64, f64, f64) -> f64 + Send + Sync + 'static,
    ) -> Self {
        self.advection_coeff = Some(Arc::new(advection_coeff));
        self
    }

    /// Add a reaction term to the PDE
    pub fn with_reaction(
        mut self,
        reaction_term: impl Fn(f64, f64, f64) -> f64 + Send + Sync + 'static,
    ) -> Self {
        self.reaction_term = Some(Arc::new(reaction_term));
        self
    }

    /// Set the finite difference scheme for spatial discretization
    ///
    /// Without effect: the differences are always central.
    pub fn with_fd_scheme(mut self, scheme: FiniteDifferenceScheme) -> Self {
        self.fd_scheme = scheme;
        self
    }

    /// Solve the PDE
    pub fn solve(&self) -> PDEResult<MOLResult> {
        let start_time = Instant::now();
        let equation = Equation {
            lines: vec![Line::new(&self.domain, 0, &self.boundary_conditions)?],
            diffusion: vec![Box::new(|[x, ..], t, u| (self.diffusion_coeff)(x, t, u))],
            speed: self
                .advection_coeff
                .iter()
                .map(|v| -> Coefficient { Box::new(move |[x, ..], t, u| v(x, t, u)) })
                .collect(),
            source: self
                .reaction_term
                .as_ref()
                .map(|f| -> Coefficient { Box::new(move |[x, ..], t, u| f(x, t, u)) }),
        };
        let u0 = equation.initial(|[x, ..]| (self.initial_condition)(x));
        let nx = u0.len();
        let rate = |t: f64, u: &[f64]| equation.rate(t, u);
        let (ode_result, ode_info) = integrate(&rate, self.time_range, u0, &self.options)?;
        let u = Array2::from_shape_vec(
            (ode_result.t.len(), nx),
            ode_result.y.into_iter().flatten().collect(),
        )
        .map_err(|e| PDEError::Other(format!("Error reshaping result: {e}")))?;
        Ok(MOLResult {
            t: ode_result.t.into(),
            u: vec![u],
            ode_info: Some(ode_info),
            computation_time: start_time.elapsed().as_secs_f64(),
        })
    }
}

/// Solve the ODEs for the grid points
pub(super) fn integrate(
    rate: &dyn Fn(f64, &[f64]) -> Array1<f64>,
    time_range: [f64; 2],
    u0: Array1<f64>,
    options: &MOLOptions,
) -> PDEResult<(ODEResult<f64>, String)> {
    let f = |t: f64, u: ArrayView1<f64>| match u.as_slice() {
        Some(u) => rate(t, u),
        None => rate(t, &u.to_vec()),
    };
    let ode_options = ODEOptions {
        method: options.ode_method,
        rtol: options.rtol,
        atol: options.atol,
        max_steps: options.max_steps.unwrap_or(1_000_000),
        ..Default::default()
    };
    let result = solve_ivp(f, time_range, u0, Some(ode_options))?;
    if !result.success {
        let reason = result.message.unwrap_or_default();
        let t = result.t.last().copied().unwrap_or(time_range[0]);
        return Err(PDEError::MOLError(format!(
            "The time integration ended at t = {t}: {reason}"
        )));
    }
    let info = format!(
        "ODE steps: {}, function evaluations: {}, successful steps: {}",
        result.n_steps, result.n_eval, result.n_accepted,
    );
    Ok((result, info))
}

/// Convert a MOLResult to a PDESolution
impl From<MOLResult> for PDESolution<f64> {
    fn from(result: MOLResult) -> Self {
        let mut grids = Vec::new();

        // Add time grid
        grids.push(result.t.clone());

        // Extract spatial grid from solution
        let nx = result.u[0].shape()[1];
        // Note: For a proper implementation, the spatial grid should be provided
        let spatial_grid = Array1::linspace(0.0, 1.0, nx);
        grids.push(spatial_grid);

        // Create solver info
        let info = PDESolverInfo {
            num_iterations: 0, // This information is not available directly
            computation_time: result.computation_time,
            residual_norm: None,
            convergence_history: None,
            method: "Method of Lines".to_string(),
        };

        PDESolution {
            grids,
            values: result.u,
            error_estimate: None,
            info,
        }
    }
}
