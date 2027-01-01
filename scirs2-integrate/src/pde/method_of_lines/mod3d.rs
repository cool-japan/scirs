//! Method of Lines for 3D parabolic PDEs
//!
//! This module implements the Method of Lines (MOL) approach for solving
//! 3D parabolic PDEs, such as the 3D heat equation and 3D advection-diffusion.

use scirs2_core::ndarray::{Array1, Array4};
use std::sync::Arc;
use std::time::Instant;

use crate::pde::finite_difference::FiniteDifferenceScheme;
use crate::pde::grid_line::{Coefficient, Equation, Line};
use crate::pde::{
    BoundaryCondition, BoundaryConditionType, BoundaryLocation, Domain, PDEError, PDEResult,
    PDESolution, PDESolverInfo,
};

/// Type alias for 3D coefficient function taking (x, y, z, t, u) and returning a value
type CoeffFn3D = Arc<dyn Fn(f64, f64, f64, f64, f64) -> f64 + Send + Sync>;

/// Result of 3D method of lines solution
pub struct MOL3DResult {
    /// Time points
    pub t: Array1<f64>,

    /// Solution values, indexed as [time, z, y, x]
    pub u: Array4<f64>,

    /// ODE solver information
    pub ode_info: Option<String>,

    /// Computation time
    pub computation_time: f64,
}

/// Method of Lines solver for 3D parabolic PDEs
///
/// Solves equations of the form:
/// ∂u/∂t + v_x ∂u/∂x + v_y ∂u/∂y + v_z ∂u/∂z
///     = D_x ∂²u/∂x² + D_y ∂²u/∂y² + D_z ∂²u/∂z² + f
/// where the coefficients and f are functions of (x, y, z, t, u)
#[derive(Clone)]
pub struct MOLParabolicSolver3D {
    /// Spatial domain
    domain: Domain,

    /// Time range [t_start, t_end]
    time_range: [f64; 2],

    /// Diffusion coefficient function D_x(x, y, z, t, u) for ∂²u/∂x²
    diffusion_x: CoeffFn3D,

    /// Diffusion coefficient function D_y(x, y, z, t, u) for ∂²u/∂y²
    diffusion_y: CoeffFn3D,

    /// Diffusion coefficient function D_z(x, y, z, t, u) for ∂²u/∂z²
    diffusion_z: CoeffFn3D,

    /// Speed v_x(x, y, z, t, u) of the advection along x
    advection_x: Option<CoeffFn3D>,

    /// Speed v_y(x, y, z, t, u) of the advection along y
    advection_y: Option<CoeffFn3D>,

    /// Speed v_z(x, y, z, t, u) of the advection along z
    advection_z: Option<CoeffFn3D>,

    /// Reaction term function f(x, y, z, t, u)
    reaction_term: Option<CoeffFn3D>,

    /// Initial condition function u(x, y, z, 0)
    initial_condition: Arc<dyn Fn(f64, f64, f64) -> f64 + Send + Sync>,

    /// Boundary conditions
    boundary_conditions: Vec<BoundaryCondition<f64>>,

    /// Finite difference scheme for spatial discretization
    fd_scheme: FiniteDifferenceScheme,

    /// Solver options
    options: super::MOLOptions,
}

impl MOLParabolicSolver3D {
    /// Create a new Method of Lines solver for 3D parabolic PDEs
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        domain: Domain,
        time_range: [f64; 2],
        diffusion_x: impl Fn(f64, f64, f64, f64, f64) -> f64 + Send + Sync + 'static,
        diffusion_y: impl Fn(f64, f64, f64, f64, f64) -> f64 + Send + Sync + 'static,
        diffusion_z: impl Fn(f64, f64, f64, f64, f64) -> f64 + Send + Sync + 'static,
        initial_condition: impl Fn(f64, f64, f64) -> f64 + Send + Sync + 'static,
        boundary_conditions: Vec<BoundaryCondition<f64>>,
        options: Option<super::MOLOptions>,
    ) -> PDEResult<Self> {
        // Validate the domain
        if domain.dimensions() != 3 {
            return Err(PDEError::DomainError(
                "Domain must be 3-dimensional for 3D parabolic solver".to_string(),
            ));
        }

        // Validate time _range
        if time_range[0] >= time_range[1] {
            return Err(PDEError::DomainError(
                "Invalid time _range: start must be less than end".to_string(),
            ));
        }

        // Validate boundary _conditions
        if boundary_conditions.len() != 6 {
            return Err(PDEError::BoundaryConditions(
                "3D parabolic PDE requires exactly 6 boundary _conditions (one for each face)"
                    .to_string(),
            ));
        }

        // Ensure we have boundary _conditions for all dimensions/faces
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
        let has_z_lower = boundary_conditions
            .iter()
            .any(|bc| bc.location == BoundaryLocation::Lower && bc.dimension == 2);
        let has_z_upper = boundary_conditions
            .iter()
            .any(|bc| bc.location == BoundaryLocation::Upper && bc.dimension == 2);

        if !has_x_lower
            || !has_x_upper
            || !has_y_lower
            || !has_y_upper
            || !has_z_lower
            || !has_z_upper
        {
            return Err(PDEError::BoundaryConditions(
                "3D parabolic PDE requires boundary _conditions for all faces of the domain"
                    .to_string(),
            ));
        }

        Ok(MOLParabolicSolver3D {
            domain,
            time_range,
            diffusion_x: Arc::new(diffusion_x),
            diffusion_y: Arc::new(diffusion_y),
            diffusion_z: Arc::new(diffusion_z),
            advection_x: None,
            advection_y: None,
            advection_z: None,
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
        advection_x: impl Fn(f64, f64, f64, f64, f64) -> f64 + Send + Sync + 'static,
        advection_y: impl Fn(f64, f64, f64, f64, f64) -> f64 + Send + Sync + 'static,
        advection_z: impl Fn(f64, f64, f64, f64, f64) -> f64 + Send + Sync + 'static,
    ) -> Self {
        self.advection_x = Some(Arc::new(advection_x));
        self.advection_y = Some(Arc::new(advection_y));
        self.advection_z = Some(Arc::new(advection_z));
        self
    }

    /// Add a reaction term to the PDE
    pub fn with_reaction(
        mut self,
        reaction_term: impl Fn(f64, f64, f64, f64, f64) -> f64 + Send + Sync + 'static,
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

    /// Solve the 3D parabolic PDE
    pub fn solve(&self) -> PDEResult<MOL3DResult> {
        let start_time = Instant::now();
        // The methods that set the speeds set all of them or none.
        let speed = [
            self.advection_x.as_ref(),
            self.advection_y.as_ref(),
            self.advection_z.as_ref(),
        ]
        .into_iter()
        .flatten()
        .map(|v| -> Coefficient { Box::new(move |[x, y, z], t, u| v(x, y, z, t, u)) })
        .collect();
        let equation = Equation {
            lines: vec![
                Line::new(&self.domain, 0, &self.boundary_conditions)?,
                Line::new(&self.domain, 1, &self.boundary_conditions)?,
                Line::new(&self.domain, 2, &self.boundary_conditions)?,
            ],
            diffusion: vec![
                Box::new(|[x, y, z], t, u| (self.diffusion_x)(x, y, z, t, u)),
                Box::new(|[x, y, z], t, u| (self.diffusion_y)(x, y, z, t, u)),
                Box::new(|[x, y, z], t, u| (self.diffusion_z)(x, y, z, t, u)),
            ],
            speed,
            source: self
                .reaction_term
                .as_ref()
                .map(|f| -> Coefficient { Box::new(move |[x, y, z], t, u| f(x, y, z, t, u)) }),
        };
        let u0 = equation.initial(|[x, y, z]| (self.initial_condition)(x, y, z));
        let lines: Vec<usize> = equation.lines.iter().map(|line| line.len()).collect();
        let rate = |t: f64, u: &[f64]| equation.rate(t, u);
        let (ode_result, ode_info) = super::integrate(&rate, self.time_range, u0, &self.options)?;
        let u = Array4::from_shape_vec(
            (ode_result.t.len(), lines[2], lines[1], lines[0]),
            ode_result.y.into_iter().flatten().collect(),
        )
        .map_err(|e| PDEError::Other(format!("Error reshaping result: {e}")))?;
        Ok(MOL3DResult {
            t: ode_result.t.into(),
            u,
            ode_info: Some(ode_info),
            computation_time: start_time.elapsed().as_secs_f64(),
        })
    }
}

/// Convert a MOL3DResult to a PDESolution
impl From<MOL3DResult> for PDESolution<f64> {
    fn from(result: MOL3DResult) -> Self {
        let mut grids = Vec::new();

        // Add time grid
        grids.push(result.t.clone());

        // Extract spatial grids from solution shape
        let nt = result.t.len();
        let nz = result.u.shape()[1];
        let ny = result.u.shape()[2];
        let nx = result.u.shape()[3];

        // Create spatial grids (we don't have the actual grid values, so use linspace)
        let z_grid = Array1::linspace(0.0, 1.0, nz);
        let y_grid = Array1::linspace(0.0, 1.0, ny);
        let x_grid = Array1::linspace(0.0, 1.0, nx);
        grids.push(z_grid);
        grids.push(y_grid);
        grids.push(x_grid);

        // Convert the 4D array to a list of 2D arrays
        // For PDESolution format, we need to flatten the spatial dimensions
        let mut values = Vec::new();
        let total_spatial_points = nx * ny * nz;

        // Reshape the 4D array (time, z, y, x) to 2D (time, spatial_points)
        let u_reshaped = result
            .u
            .into_shape_with_order((nt, total_spatial_points))
            .expect("Operation failed");

        // Create a single 2D array with time on one dimension and flattened spatial points on the other
        values.push(u_reshaped.t().to_owned());

        // Create solver info
        let info = PDESolverInfo {
            num_iterations: 0, // This information is not available directly
            computation_time: result.computation_time,
            residual_norm: None,
            convergence_history: None,
            method: "Method of Lines (3D)".to_string(),
        };

        PDESolution {
            grids,
            values,
            error_estimate: None,
            info,
        }
    }
}
