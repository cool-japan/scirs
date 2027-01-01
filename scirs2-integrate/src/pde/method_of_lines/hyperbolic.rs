//! Method of Lines for hyperbolic PDEs
//!
//! This module implements the Method of Lines (MOL) approach for solving
//! hyperbolic PDEs, such as the wave equation.

use scirs2_core::ndarray::{Array1, Array2};
use std::sync::Arc;
use std::time::Instant;

use crate::pde::finite_difference::FiniteDifferenceScheme;
use crate::pde::grid_line::Line;
use crate::pde::{
    BoundaryCondition, BoundaryConditionType, BoundaryLocation, Domain, PDEError, PDEResult,
    PDESolution, PDESolverInfo,
};

/// Type alias for 1D coefficient function taking (x, t, u) and returning a value
type CoeffFn1D = Arc<dyn Fn(f64, f64, f64) -> f64 + Send + Sync>;

/// Result of hyperbolic PDE solution
pub struct MOLHyperbolicResult {
    /// Time points
    pub t: Array1<f64>,

    /// Solution values, indexed as [time, space]
    pub u: Array2<f64>,

    /// First-order time derivative values (∂u/∂t)
    pub u_t: Array2<f64>,

    /// ODE solver information
    pub ode_info: Option<String>,

    /// Computation time
    pub computation_time: f64,
}

/// Method of Lines solver for 1D Wave Equation
///
/// Solves the equation: ∂²u/∂t² = c² ∂²u/∂x² + f(x,t,u)
#[derive(Clone)]
pub struct MOLWaveEquation1D {
    /// Spatial domain
    domain: Domain,

    /// Time range [t_start, t_end]
    time_range: [f64; 2],

    /// Wave speed (squared) coefficient c²(x, t, u)
    wave_speed_squared: CoeffFn1D,

    /// Source term function f(x, t, u)
    source_term: Option<CoeffFn1D>,

    /// Initial condition function u(x, 0)
    initial_condition: Arc<dyn Fn(f64) -> f64 + Send + Sync>,

    /// Initial velocity function ∂u/∂t(x, 0)
    initial_velocity: Arc<dyn Fn(f64) -> f64 + Send + Sync>,

    /// Boundary conditions
    boundary_conditions: Vec<BoundaryCondition<f64>>,

    /// Finite difference scheme for spatial discretization
    fd_scheme: FiniteDifferenceScheme,

    /// Solver options
    options: super::MOLOptions,
}

impl MOLWaveEquation1D {
    /// Create a new Method of Lines solver for the 1D wave equation
    pub fn new(
        domain: Domain,
        time_range: [f64; 2],
        wave_speed_squared: impl Fn(f64, f64, f64) -> f64 + Send + Sync + 'static,
        initial_condition: impl Fn(f64) -> f64 + Send + Sync + 'static,
        initial_velocity: impl Fn(f64) -> f64 + Send + Sync + 'static,
        boundary_conditions: Vec<BoundaryCondition<f64>>,
        options: Option<super::MOLOptions>,
    ) -> PDEResult<Self> {
        // Validate the domain
        if domain.dimensions() != 1 {
            return Err(PDEError::DomainError(
                "Domain must be 1-dimensional for 1D wave equation solver".to_string(),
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
                "1D wave equation requires exactly 2 boundary _conditions".to_string(),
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
                "1D wave equation requires both lower and upper boundary _conditions".to_string(),
            ));
        }

        Ok(MOLWaveEquation1D {
            domain,
            time_range,
            wave_speed_squared: Arc::new(wave_speed_squared),
            source_term: None,
            initial_condition: Arc::new(initial_condition),
            initial_velocity: Arc::new(initial_velocity),
            boundary_conditions,
            fd_scheme: FiniteDifferenceScheme::CentralDifference,
            options: options.unwrap_or_default(),
        })
    }

    /// Add a source term to the wave equation
    pub fn with_source(
        mut self,
        source_term: impl Fn(f64, f64, f64) -> f64 + Send + Sync + 'static,
    ) -> Self {
        self.source_term = Some(Arc::new(source_term));
        self
    }

    /// Set the finite difference scheme for spatial discretization
    ///
    /// Without effect: the differences are always central.
    pub fn with_fd_scheme(mut self, scheme: FiniteDifferenceScheme) -> Self {
        self.fd_scheme = scheme;
        self
    }

    /// Solve the wave equation
    pub fn solve(&self) -> PDEResult<MOLHyperbolicResult> {
        let start_time = Instant::now();
        let line = Line::new(&self.domain, 0, &self.boundary_conditions)?;
        let nx = line.len();
        // First the values, then the velocities
        let y0 = Array1::from_shape_fn(2 * nx, |k| match (k.checked_sub(nx), line.fixed(k % nx)) {
            (None, Some(value)) => value,
            (Some(_), Some(_)) => 0.0,
            (None, None) => (self.initial_condition)(line.points[k]),
            (Some(i), None) => (self.initial_velocity)(line.points[i]),
        });
        let rate = |t: f64, y: &[f64]| {
            let (u, v) = y.split_at(nx);
            let mut rate = Array1::zeros(2 * nx);
            for i in (0..nx).filter(|i| line.fixed(*i).is_none()) {
                let x = line.points[i];
                let squared_speed = (self.wave_speed_squared)(x, t, u[i]);
                rate[i] = v[i];
                rate[nx + i] = line.transport(i, squared_speed, 0.0, |j| u[j])
                    + self.source_term.as_ref().map_or(0.0, |f| f(x, t, u[i]));
            }
            rate
        };
        let (ode_result, ode_info) = super::integrate(&rate, self.time_range, y0, &self.options)?;
        let part = |first: usize| {
            Array2::from_shape_fn((ode_result.t.len(), nx), |(k, i)| {
                ode_result.y[k][first + i]
            })
        };
        Ok(MOLHyperbolicResult {
            u: part(0),
            u_t: part(nx),
            t: Array1::from_vec(ode_result.t.clone()),
            ode_info: Some(ode_info),
            computation_time: start_time.elapsed().as_secs_f64(),
        })
    }
}

/// Convert a MOLHyperbolicResult to a PDESolution
impl From<MOLHyperbolicResult> for PDESolution<f64> {
    fn from(result: MOLHyperbolicResult) -> Self {
        let mut grids = Vec::new();

        // Add time grid
        grids.push(result.t.clone());

        // Extract spatial grid from solution
        let nx = result.u.shape()[1];

        // Note: For a proper implementation, the spatial grid should be provided
        let spatial_grid = Array1::linspace(0.0, 1.0, nx);
        grids.push(spatial_grid);

        // Create solver info
        let info = PDESolverInfo {
            num_iterations: 0, // This information is not available directly
            computation_time: result.computation_time,
            residual_norm: None,
            convergence_history: None,
            method: "Method of Lines (Hyperbolic)".to_string(),
        };

        // For hyperbolic PDEs, we return both u and u_t as values
        let values = vec![result.u, result.u_t];

        PDESolution {
            grids,
            values,
            error_estimate: None,
            info,
        }
    }
}
