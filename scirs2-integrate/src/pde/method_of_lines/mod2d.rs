//! Method of Lines for 2D parabolic PDEs
//!
//! This module implements the Method of Lines (MOL) approach for solving
//! 2D parabolic PDEs, such as the 2D heat equation and 2D advection-diffusion.

use scirs2_core::ndarray::{s, Array1, Array2, Array3};
use std::sync::Arc;
use std::time::Instant;

use crate::pde::finite_difference::FiniteDifferenceScheme;
use crate::pde::grid_line::{Coefficient, Equation, Line};
use crate::pde::{
    BoundaryCondition, BoundaryConditionType, BoundaryLocation, Domain, PDEError, PDEResult,
    PDESolution, PDESolverInfo,
};

/// Type alias for 2D coefficient function taking (x, y, t, u) and returning a value
type CoeffFn2D = Arc<dyn Fn(f64, f64, f64, f64) -> f64 + Send + Sync>;

/// Result of 2D method of lines solution
pub struct MOL2DResult {
    /// Time points
    pub t: Array1<f64>,

    /// Solution values, indexed as [time, y, x]
    pub u: Array3<f64>,

    /// ODE solver information
    pub ode_info: Option<String>,

    /// Computation time
    pub computation_time: f64,
}

/// Method of Lines solver for 2D parabolic PDEs
///
/// Solves equations of the form:
/// ∂u/∂t + v_x ∂u/∂x + v_y ∂u/∂y = D_x ∂²u/∂x² + D_y ∂²u/∂y² + f
/// where the coefficients and f are functions of (x, y, t, u)
#[derive(Clone)]
pub struct MOLParabolicSolver2D {
    /// Spatial domain
    domain: Domain,

    /// Time range [t_start, t_end]
    time_range: [f64; 2],

    /// Diffusion coefficient function D_x(x, y, t, u) for ∂²u/∂x²
    diffusion_x: CoeffFn2D,

    /// Diffusion coefficient function D_y(x, y, t, u) for ∂²u/∂y²
    diffusion_y: CoeffFn2D,

    /// Speed v_x(x, y, t, u) of the advection along x
    advection_x: Option<CoeffFn2D>,

    /// Speed v_y(x, y, t, u) of the advection along y
    advection_y: Option<CoeffFn2D>,

    /// Reaction term function f(x, y, t, u)
    reaction_term: Option<CoeffFn2D>,

    /// Initial condition function u(x, y, 0)
    initial_condition: Arc<dyn Fn(f64, f64) -> f64 + Send + Sync>,

    /// Boundary conditions
    boundary_conditions: Vec<BoundaryCondition<f64>>,

    /// Finite difference scheme for spatial discretization
    fd_scheme: FiniteDifferenceScheme,

    /// Solver options
    options: super::MOLOptions,
}

impl MOLParabolicSolver2D {
    /// Create a new Method of Lines solver for 2D parabolic PDEs
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        domain: Domain,
        time_range: [f64; 2],
        diffusion_x: impl Fn(f64, f64, f64, f64) -> f64 + Send + Sync + 'static,
        diffusion_y: impl Fn(f64, f64, f64, f64) -> f64 + Send + Sync + 'static,
        initial_condition: impl Fn(f64, f64) -> f64 + Send + Sync + 'static,
        boundary_conditions: Vec<BoundaryCondition<f64>>,
        options: Option<super::MOLOptions>,
    ) -> PDEResult<Self> {
        // Validate the domain
        if domain.dimensions() != 2 {
            return Err(PDEError::DomainError(
                "Domain must be 2-dimensional for 2D parabolic solver".to_string(),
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
                "2D parabolic PDE requires exactly 4 boundary _conditions (one for each edge)"
                    .to_string(),
            ));
        }

        // Ensure we have boundary _conditions for all dimensions/edges
        let has_x_lower = boundary_conditions
            .iter()
            .any(|bc| bc.location == BoundaryLocation::Lower && bc.dimension == 0);
        let has_x_upper = boundary_conditions
            .iter()
            .any(|bc| bc.location == BoundaryLocation::Upper && bc.dimension == 0);
        let has_y_lower = boundary_conditions
            .iter()
            .any(|bc| bc.location == BoundaryLocation::Lower && bc.dimension == 1);
        let has_y_upper = boundary_conditions
            .iter()
            .any(|bc| bc.location == BoundaryLocation::Upper && bc.dimension == 1);

        if !has_x_lower || !has_x_upper || !has_y_lower || !has_y_upper {
            return Err(PDEError::BoundaryConditions(
                "2D parabolic PDE requires boundary _conditions for all edges of the domain"
                    .to_string(),
            ));
        }

        Ok(MOLParabolicSolver2D {
            domain,
            time_range,
            diffusion_x: Arc::new(diffusion_x),
            diffusion_y: Arc::new(diffusion_y),
            advection_x: None,
            advection_y: None,
            reaction_term: None,
            initial_condition: Arc::new(initial_condition),
            boundary_conditions,
            fd_scheme: FiniteDifferenceScheme::CentralDifference,
            options: options.unwrap_or_default(),
        })
    }

    /// Add advection terms to the PDE
    pub fn with_advection(
        mut self,
        advection_x: impl Fn(f64, f64, f64, f64) -> f64 + Send + Sync + 'static,
        advection_y: impl Fn(f64, f64, f64, f64) -> f64 + Send + Sync + 'static,
    ) -> Self {
        self.advection_x = Some(Arc::new(advection_x));
        self.advection_y = Some(Arc::new(advection_y));
        self
    }

    /// Add a reaction term to the PDE
    pub fn with_reaction(
        mut self,
        reaction_term: impl Fn(f64, f64, f64, f64) -> f64 + Send + Sync + 'static,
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

    /// Solve the 2D parabolic PDE
    pub fn solve(&self) -> PDEResult<MOL2DResult> {
        let start_time = Instant::now();
        // The methods that set the speeds set all of them or none.
        let speed = [self.advection_x.as_ref(), self.advection_y.as_ref()]
            .into_iter()
            .flatten()
            .map(|v| -> Coefficient { Box::new(move |[x, y, _], t, u| v(x, y, t, u)) })
            .collect();
        let equation = Equation {
            lines: vec![
                Line::new(&self.domain, 0, &self.boundary_conditions)?,
                Line::new(&self.domain, 1, &self.boundary_conditions)?,
            ],
            diffusion: vec![
                Box::new(|[x, y, _], t, u| (self.diffusion_x)(x, y, t, u)),
                Box::new(|[x, y, _], t, u| (self.diffusion_y)(x, y, t, u)),
            ],
            speed,
            source: self
                .reaction_term
                .as_ref()
                .map(|f| -> Coefficient { Box::new(move |[x, y, _], t, u| f(x, y, t, u)) }),
        };
        let u0 = equation.initial(|[x, y, _]| (self.initial_condition)(x, y));
        let lines: Vec<usize> = equation.lines.iter().map(|line| line.len()).collect();
        let rate = |t: f64, u: &[f64]| equation.rate(t, u);
        let (ode_result, ode_info) = super::integrate(&rate, self.time_range, u0, &self.options)?;
        let u = Array3::from_shape_vec(
            (ode_result.t.len(), lines[1], lines[0]),
            ode_result.y.into_iter().flatten().collect(),
        )
        .map_err(|e| PDEError::Other(format!("Error reshaping result: {e}")))?;
        Ok(MOL2DResult {
            t: ode_result.t.into(),
            u,
            ode_info: Some(ode_info),
            computation_time: start_time.elapsed().as_secs_f64(),
        })
    }
}

/// Convert a MOL2DResult to a PDESolution
impl From<MOL2DResult> for PDESolution<f64> {
    fn from(result: MOL2DResult) -> Self {
        let mut grids = Vec::new();

        // Add time grid
        grids.push(result.t.clone());

        // Extract spatial grids from solution shape
        let nt = result.t.len();
        let ny = result.u.shape()[1];
        let nx = result.u.shape()[2];

        // Create spatial grids (we don't have the actual grid values, so use linspace)
        let y_grid = Array1::linspace(0.0, 1.0, ny);
        let x_grid = Array1::linspace(0.0, 1.0, nx);
        grids.push(y_grid);
        grids.push(x_grid);

        // Convert the 3D array to 2D arrays, one per time step
        let mut values = Vec::new();
        for t_idx in 0..nt {
            let time_slice = result.u.slice(s![t_idx, .., ..]).to_owned();
            values.push(time_slice);
        }

        // Create solver info
        let info = PDESolverInfo {
            num_iterations: 0, // This information is not available directly
            computation_time: result.computation_time,
            residual_norm: None,
            convergence_history: None,
            method: "Method of Lines (2D)".to_string(),
        };

        PDESolution {
            grids,
            values,
            error_estimate: None,
            info,
        }
    }
}
