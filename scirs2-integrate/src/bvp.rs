//! Boundary Value Problem solvers for ODEs
//!
//! This module provides numerical solvers for boundary value problems (BVPs)
//! of ordinary differential equations.

use crate::bvp_newton::{solve, uniform, Problem};
use crate::common::IntegrateFloat;
use crate::error::{IntegrateError, IntegrateResult};
use crate::ode::types::{ODEMethod, ODEOptions};
use scirs2_core::ndarray::{Array1, ArrayView1};

/// Options for controlling the behavior of the BVP solver
#[derive(Debug, Clone)]
pub struct BVPOptions<F: IntegrateFloat> {
    /// Maximum number of Newton iterations, on all meshes together
    pub max_iter: usize,
    /// Tolerance for the residual of the differential equation between the mesh points, relative
    /// to `1 + |f|`. On a fixed mesh, only the equations for the mesh points are solved to it.
    pub tol: F,
    /// The mesh may be refined up to twice this number of nodes, or 5000 if that is more
    pub n_nodes: usize,
    /// Without effect: no initial value problems are solved
    pub ode_options: ODEOptions<F>,
    /// Whether to use a fixed or adaptive mesh
    pub fixed_mesh: bool,
}

impl<F: IntegrateFloat> Default for BVPOptions<F> {
    fn default() -> Self {
        Self {
            max_iter: 50,
            tol: F::from_f64(1e-6).expect("Operation failed"),
            n_nodes: 10,
            ode_options: ODEOptions {
                method: ODEMethod::RK45,
                rtol: F::from_f64(1e-4).expect("Operation failed"),
                atol: F::from_f64(1e-6).expect("Operation failed"),
                ..Default::default()
            },
            fixed_mesh: false,
        }
    }
}

/// Result of a BVP solution
#[derive(Debug, Clone)]
pub struct BVPResult<F: IntegrateFloat> {
    /// Mesh points (values of the independent variable)
    pub x: Vec<F>,
    /// Solution values at each mesh point
    pub y: Vec<Array1<F>>,
    /// Number of iterations performed
    pub n_iter: usize,
    /// Flag indicating successful convergence
    pub success: bool,
    /// Optional message (e.g., error message)
    pub message: Option<String>,
    /// Largest residual of the differential equation in an interval, relative to `1 + |f|`
    pub residual_norm: F,
}

/// Solve a two-point boundary value problem for a system of ODEs
///
/// # Arguments
///
/// * `fun` - The right-hand side of the ODE system y'(x) = fun(x, y)
/// * `bc` - The boundary condition function, returns residuals at the boundary
/// * `x` - The initial mesh (or None for equidistant points from 0 to 1)
/// * `y_init` - Initial guess for the solution at each mesh point
/// * `options` - Optional solver parameters
///
/// # Returns
///
/// * `IntegrateResult<BVPResult<F>>` - The solution or an error
///
/// # Examples
///
/// ```
/// use scirs2_core::ndarray::{array, Array1, ArrayView1};
/// use scirs2_integrate::bvp::{solve_bvp, BVPOptions};
///
/// // y'' = -y as a system, with y(0) = 0 and y(1) = 1
/// let fun = |_x: f64, y: ArrayView1<f64>| array![y[1], -y[0]];
/// let bc = |ya: ArrayView1<f64>, yb: ArrayView1<f64>| array![ya[0], yb[0] - 1.0];
///
/// let x = vec![0.0, 0.5, 1.0];
/// let y_init = vec![array![0.0, 1.0]; 3];
///
/// let result = solve_bvp(fun, bc, Some(x), y_init, None).expect("a regular problem");
/// assert!(result.success);
/// assert!((result.y[0][1] - 1.0 / 1f64.sin()).abs() < 1e-6);
/// ```
#[allow(dead_code)]
pub fn solve_bvp<F, FunType, BCType>(
    fun: FunType,
    bc: BCType,
    x: Option<Vec<F>>,
    y_init: Vec<Array1<F>>,
    options: Option<BVPOptions<F>>,
) -> IntegrateResult<BVPResult<F>>
where
    F: IntegrateFloat,
    FunType: Fn(F, ArrayView1<F>) -> Array1<F> + Copy,
    BCType: Fn(ArrayView1<F>, ArrayView1<F>) -> Array1<F>,
{
    // Get options or defaults
    let opts = options.unwrap_or_default();

    // Validate inputs
    if y_init.is_empty() {
        return Err(IntegrateError::ValueError(
            "Initial guess cannot be empty".to_string(),
        ));
    }

    let n_dim = y_init[0].len();
    for y in &y_init {
        if y.len() != n_dim {
            return Err(IntegrateError::ValueError(
                "All initial guess vectors must have the same dimension".to_string(),
            ));
        }
    }

    let mesh = match x {
        Some(mesh) if mesh.len() == y_init.len() => mesh,
        Some(_) => {
            return Err(IntegrateError::ValueError(
                "Mesh size must match initial guess size".to_string(),
            ))
        }
        None => uniform([F::zero(), F::one()], y_init.len()),
    };
    let special = vec![mesh[0], mesh[mesh.len() - 1]];
    let problem = Problem {
        fun: &fun,
        conditions: &|y| bc(y[0].view(), y[1].view()),
        special,
    };
    solve(&problem, mesh, y_init, &opts)
}

/// Solve second-order equations with conditions at both ends
///
/// The unknowns are functions followed by their derivatives, `[u₁, …, uₘ, u₁', …, uₘ']`.
///
/// # Arguments
///
/// * `fun` - The right-hand side of the ODE system y'(x) = fun(x, y)
/// * `x_span` - The interval [a, b] for the boundary value problem
/// * `bc_type` - `"dirichlet"` gives u at both ends, `"neumann"` u' at both ends, and `"mixed"` u
///   at a and u' at b
/// * `bc_values` - The values of all unknowns at a and b. Those that `bc_type` does not use serve
///   as the initial guess only.
/// * `n_points` - Number of points in the initial mesh
/// * `options` - Optional solver parameters
///
/// # Returns
///
/// * `IntegrateResult<BVPResult<F>>` - The solution or an error
#[allow(dead_code)]
pub fn solve_bvp_auto<F, FunType>(
    fun: FunType,
    x_span: [F; 2],
    bc_type: &str,
    bc_values: &[Array1<F>; 2],
    n_points: usize,
    options: Option<BVPOptions<F>>,
) -> IntegrateResult<BVPResult<F>>
where
    F: IntegrateFloat,
    FunType: Fn(F, ArrayView1<F>) -> Array1<F> + Copy,
{
    let invalid = |reason: &str| Err(IntegrateError::ValueError(reason.to_string()));
    let [a, b] = x_span;
    if a.is_nan() || b.is_nan() || a >= b {
        return invalid("Invalid interval: left bound must be less than right bound");
    }
    if n_points < 2 {
        return invalid("At least 2 mesh points are necessary");
    }
    let n_dim = bc_values[0].len();
    if bc_values[1].len() != n_dim {
        return invalid("Boundary values must have the same dimension at both endpoints");
    }
    if n_dim == 0 || n_dim % 2 == 1 {
        return invalid("The unknowns have to be functions followed by their derivatives");
    }
    let half = n_dim / 2;
    let [at_a, at_b] = match bc_type.to_lowercase().as_str() {
        "dirichlet" => [0, 0],
        "neumann" => [half, half],
        "mixed" => [0, half],
        _ => {
            return Err(IntegrateError::ValueError(format!(
            "Unsupported boundary condition type: {bc_type}. Use 'dirichlet', 'neumann', or 'mixed'."
        )))
        }
    };
    let mesh = uniform(x_span, n_points);
    let y_init = mesh
        .iter()
        .map(|x| {
            let t = (*x - a) / (b - a);
            &bc_values[0] * (F::one() - t) + &bc_values[1] * t
        })
        .collect();
    let bc = |ya: ArrayView1<F>, yb: ArrayView1<F>| {
        Array1::from_shape_fn(n_dim, |k| match k.checked_sub(half) {
            None => ya[at_a + k] - bc_values[0][at_a + k],
            Some(k) => yb[at_b + k] - bc_values[1][at_b + k],
        })
    };
    solve_bvp(fun, bc, Some(mesh), y_init, options)
}

#[cfg(test)]
mod tests {
    use scirs2_core::ndarray::array;

    #[test]
    fn test_linear_system_solver() {
        // Test with a simple 2x2 system
        let a = array![[2.0, 1.0], [1.0, 3.0]];
        let b = array![5.0, 8.0];

        // Using crate's utils module function instead
        let x = crate::utils::solve_linear_system(a.view(), b.view())
            .expect("Linear system should solve successfully for test data");

        // 2 * 1.4 + 2.2 = 5 and 1.4 + 3 * 2.2 = 8
        assert!((x[0] - 1.4_f64).abs() < 1e-14, "x[0] = {}", x[0]);
        assert!((x[1] - 2.2_f64).abs() < 1e-14, "x[1] = {}", x[1]);
    }
}
