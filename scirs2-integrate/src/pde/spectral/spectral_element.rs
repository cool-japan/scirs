//! Spectral Element Methods (SEM) for solving PDEs
//!
//! This module provides implementations of spectral element methods,
//! which combine the accuracy of spectral methods with the geometric
//! flexibility of finite element methods. This approach allows for
//! high-order polynomial approximations on complex geometries.
//!
//! Key features:
//! - High-order polynomial basis functions (using nodal Lagrange polynomials)
//! - Domain decomposition into elements (quadrilaterals in 2D)
//! - Gauss-Lobatto-Legendre quadrature for integration
//! - Isoparametric mapping for curved elements
//! - Exponential convergence for smooth solutions

use scirs2_core::ndarray::{Array1, Array2};
use std::time::Instant;

use crate::pde::spectral::{legendre_diff_matrix, legendre_points};
use crate::pde::{
    BoundaryCondition, BoundaryConditionType, BoundaryLocation, Domain, PDEError, PDEResult,
    PDESolution, PDESolverInfo,
};

/// Quadrilateral element for 2D spectral element methods
#[derive(Debug, Clone)]
pub struct QuadElement {
    /// Element ID
    pub id: usize,

    /// Global coordinates of element vertices (4 corners, counterclockwise ordering)
    pub vertices: [(f64, f64); 4],

    /// Global indices of nodes in this element
    pub node_indices: Vec<usize>,

    /// Element boundary conditions (if any)
    pub boundary_edges: Vec<(usize, usize, Option<BoundaryConditionType>)>,
}

/// Spectral element mesh for 2D problems
#[derive(Debug, Clone)]
pub struct SpectralElementMesh2D {
    /// Elements in the mesh
    pub elements: Vec<QuadElement>,

    /// Global node coordinates (x, y)
    pub nodes: Vec<(f64, f64)>,

    /// Global-to-local mapping for nodes
    pub global_to_local: Vec<Vec<(usize, usize, usize)>>, // (element_id, i, j)

    /// Boundary nodes with condition info
    pub boundary_nodes: Vec<(usize, BoundaryConditionType)>,

    /// Polynomial order in each direction
    pub order: (usize, usize),

    /// Total number of nodes in the mesh
    pub num_nodes: usize,
}

impl SpectralElementMesh2D {
    /// Create a new rectangular spectral element mesh
    ///
    /// # Arguments
    ///
    /// * `x_range` - Range for the x-coordinate domain [x_min, x_max]
    /// * `y_range` - Range for the y-coordinate domain [y_min, y_max]
    /// * `nx` - Number of elements in the x direction
    /// * `ny` - Number of elements in the y direction
    /// * `order` - Polynomial order in each element (p, p)
    ///
    /// # Returns
    ///
    /// * A structured rectangular mesh of quadrilateral elements
    pub fn rectangular(
        x_range: [f64; 2],
        y_range: [f64; 2],
        nx: usize,
        ny: usize,
        order: usize,
    ) -> PDEResult<Self> {
        if nx == 0 || ny == 0 {
            return Err(PDEError::DomainError(
                "Number of elements must be at least 1 in each direction".to_string(),
            ));
        }

        if order < 1 {
            return Err(PDEError::DomainError(
                "Polynomial order must be at least 1".to_string(),
            ));
        }

        let [x_min, x_max] = x_range;
        let [y_min, y_max] = y_range;

        let dx = (x_max - x_min) / nx as f64;
        let dy = (y_max - y_min) / ny as f64;

        // Number of nodes in each direction per element (order + 1)
        let n = order + 1;

        // Generate Gauss-Lobatto-Legendre points in 1D (scaled to [0, 1])
        let (xi_pts_, _) = legendre_points(n);
        let xi = (xi_pts_ + 1.0) * 0.5;

        // Create elements and nodes
        let mut elements = Vec::with_capacity(nx * ny);
        let mut nodes = Vec::new();
        let mut boundary_nodes = Vec::new();

        // The nodes of all elements form a grid, whose points on the edges belong to several elements.
        let (columns, rows) = (nx * order + 1, ny * order + 1);
        let along =
            |start: f64, size: f64, k: usize| start + ((k / order) as f64 + xi[k % order]) * size;
        for j in 0..rows {
            for i in 0..columns {
                if i == 0 || i + 1 == columns || j == 0 || j + 1 == rows {
                    boundary_nodes.push((nodes.len(), BoundaryConditionType::Dirichlet));
                }
                nodes.push((along(x_min, dx, i), along(y_min, dy, j)));
            }
        }
        let node_count = nodes.len();

        // Initialize global to local mapping
        let mut global_to_local = vec![Vec::new(); node_count];

        // Now create elements using the global node indices
        for ey in 0..ny {
            for ex in 0..nx {
                let element_id = ey * nx + ex;

                // Element vertices (corners)
                let vertices = [
                    (x_min + ex as f64 * dx, y_min + ey as f64 * dy),
                    (x_min + (ex + 1) as f64 * dx, y_min + ey as f64 * dy),
                    (x_min + (ex + 1) as f64 * dx, y_min + (ey + 1) as f64 * dy),
                    (x_min + ex as f64 * dx, y_min + (ey + 1) as f64 * dy),
                ];

                // Collect all node indices for this element
                let mut node_indices = Vec::with_capacity(n * n);

                for j in 0..n {
                    for i in 0..n {
                        let global_i = ex * (n - 1) + i;
                        let global_j = ey * (n - 1) + j;

                        let idx = global_j * (nx * order + 1) + global_i;
                        node_indices.push(idx);

                        // Update global to local mapping
                        global_to_local[idx].push((element_id, i, j));
                    }
                }

                // Determine element boundary edges
                let mut boundary_edges = Vec::new();

                // Check if element is on domain boundary
                if ex == 0 {
                    // Left boundary
                    boundary_edges.push((0, 3, Some(BoundaryConditionType::Dirichlet)));
                }
                if ex == nx - 1 {
                    // Right boundary
                    boundary_edges.push((1, 2, Some(BoundaryConditionType::Dirichlet)));
                }
                if ey == 0 {
                    // Bottom boundary
                    boundary_edges.push((0, 1, Some(BoundaryConditionType::Dirichlet)));
                }
                if ey == ny - 1 {
                    // Top boundary
                    boundary_edges.push((2, 3, Some(BoundaryConditionType::Dirichlet)));
                }

                // Create the element
                let element = QuadElement {
                    id: element_id,
                    vertices,
                    node_indices,
                    boundary_edges,
                };

                elements.push(element);
            }
        }

        Ok(SpectralElementMesh2D {
            elements,
            nodes,
            global_to_local,
            boundary_nodes,
            order: (order, order),
            num_nodes: node_count,
        })
    }

    /// Update the boundary conditions on the mesh
    ///
    /// A corner between a side with a Dirichlet condition and another side belongs to the former.
    ///
    /// # Arguments
    ///
    /// * `boundary_conditions` - Vector of boundary conditions to apply
    ///
    /// # Returns
    ///
    /// * `PDEResult<()>` - Result indicating success or error
    pub fn set_boundary_conditions(
        &mut self,
        boundary_conditions: &[BoundaryCondition<f64>],
    ) -> PDEResult<()> {
        if let Some(bc) = boundary_conditions.iter().find(|bc| bc.dimension > 1) {
            return Err(PDEError::DomainError(format!(
                "Invalid dimension: {}",
                bc.dimension
            )));
        }
        // Dirichlet conditions come last, so that they stay at the corners.
        let (fixed, natural): (Vec<_>, Vec<_>) = boundary_conditions
            .iter()
            .partition(|bc| bc.bc_type == BoundaryConditionType::Dirichlet);
        let mut kinds = vec![None; self.num_nodes];
        for bc in natural.into_iter().chain(fixed) {
            let side = side(bc);
            for element in &mut self.elements {
                let nodes = edge_nodes(side, self.order.0);
                for (_, _, kind) in element
                    .boundary_edges
                    .iter_mut()
                    .filter(|edge| (edge.0, edge.1) == side)
                {
                    *kind = Some(bc.bc_type);
                    for local in &nodes {
                        kinds[element.node_indices[*local]] = Some(bc.bc_type);
                    }
                }
            }
        }
        for (node, kind) in &mut self.boundary_nodes {
            *kind = kinds[*node].unwrap_or(*kind);
        }
        Ok(())
    }
}

/// The corners of an element that bound its edge on the side of a condition
fn side(bc: &BoundaryCondition<f64>) -> (usize, usize) {
    match (bc.dimension, bc.location) {
        (0, BoundaryLocation::Lower) => (0, 3),
        (0, BoundaryLocation::Upper) => (1, 2),
        (_, BoundaryLocation::Lower) => (0, 1),
        (_, BoundaryLocation::Upper) => (2, 3),
    }
}

/// Local indices of the nodes on an edge
fn edge_nodes(side: (usize, usize), order: usize) -> Vec<usize> {
    let n = order + 1;
    (0..n)
        .map(|k| match side {
            (0, 3) => k * n,
            (1, 2) => k * n + order,
            (0, 1) => k,
            _ => order * n + k,
        })
        .collect()
}

/// Options for spectral element methods
#[derive(Debug, Clone)]
pub struct SpectralElementOptions {
    /// Polynomial order in each direction
    pub order: usize,

    /// Number of elements in x direction
    pub nx: usize,

    /// Number of elements in y direction
    pub ny: usize,

    /// Maximum iterations for iterative solvers
    pub max_iterations: usize,

    /// Tolerance for convergence
    pub tolerance: f64,

    /// Whether to save convergence history
    pub save_convergence_history: bool,

    /// Print detailed progress information
    pub verbose: bool,
}

impl Default for SpectralElementOptions {
    fn default() -> Self {
        SpectralElementOptions {
            order: 4,
            nx: 4,
            ny: 4,
            max_iterations: 1000,
            tolerance: 1e-10,
            save_convergence_history: false,
            verbose: false,
        }
    }
}

/// Result from spectral element method solution
#[derive(Debug, Clone)]
pub struct SpectralElementResult {
    /// Solution values at each node
    pub u: Array1<f64>,

    /// Node coordinates (x, y)
    pub nodes: Vec<(f64, f64)>,

    /// Element connectivity
    pub elements: Vec<QuadElement>,

    /// Residual norm
    pub residual_norm: f64,

    /// Number of iterations performed
    pub num_iterations: usize,

    /// Computation time
    pub computation_time: f64,

    /// Convergence history
    pub convergence_history: Option<Vec<f64>>,
}

/// 2D Poisson solver using spectral element method
///
/// Solves: ∇²u = f(x,y) with appropriate boundary conditions
///
/// The derivative in Neumann and Robin conditions is that along the axis, `∂u/∂x` or `∂u/∂y`, on
/// both sides of the domain, as in the finite difference solvers. On a side without a condition,
/// u is zero.
pub struct SpectralElementPoisson2D {
    /// Computational domain
    domain: Domain,

    /// Source term function f(x, y)
    source_term: Box<dyn Fn(f64, f64) -> f64 + Send + Sync>,

    /// Boundary conditions
    boundary_conditions: Vec<BoundaryCondition<f64>>,

    /// Solver options
    options: SpectralElementOptions,
}

impl SpectralElementPoisson2D {
    /// Create a new spectral element Poisson solver
    ///
    /// # Arguments
    ///
    /// * `domain` - Computational domain
    /// * `source_term` - Function f(x,y) for the Poisson equation ∇²u = f(x,y)
    /// * `boundary_conditions` - Boundary conditions for the domain
    /// * `options` - Solver options (or None for defaults)
    ///
    /// # Returns
    ///
    /// * `PDEResult<Self>` - New solver instance
    pub fn new(
        domain: Domain,
        source_term: impl Fn(f64, f64) -> f64 + Send + Sync + 'static,
        boundary_conditions: Vec<BoundaryCondition<f64>>,
        options: Option<SpectralElementOptions>,
    ) -> PDEResult<Self> {
        // Validate domain
        if domain.dimensions() != 2 {
            return Err(PDEError::DomainError(
                "Domain must be 2-dimensional for 2D spectral element solver".to_string(),
            ));
        }

        // Validate boundary _conditions
        for bc in &boundary_conditions {
            if bc.dimension >= 2 {
                return Err(PDEError::BoundaryConditions(format!(
                    "Invalid dimension {} in boundary condition",
                    bc.dimension
                )));
            }

            match bc.bc_type {
                BoundaryConditionType::Dirichlet => {}
                BoundaryConditionType::Neumann => {}
                BoundaryConditionType::Robin => {
                    if bc.coefficients.is_none() {
                        return Err(PDEError::BoundaryConditions(
                            "Robin boundary _conditions require coefficients".to_string(),
                        ));
                    }
                }
                BoundaryConditionType::Periodic => {
                    return Err(PDEError::BoundaryConditions(
                        "Periodic boundary _conditions not implemented for spectral element method"
                            .to_string(),
                    ));
                }
            }
        }

        let options = options.unwrap_or_default();

        Ok(SpectralElementPoisson2D {
            domain,
            source_term: Box::new(source_term),
            boundary_conditions,
            options,
        })
    }

    /// Solve the Poisson equation using spectral element method
    ///
    /// # Returns
    ///
    /// * `PDEResult<SpectralElementResult>` - Solution result
    pub fn solve(&self) -> PDEResult<SpectralElementResult> {
        let start_time = Instant::now();

        // Extract domain information
        let x_range = &self.domain.ranges[0];
        let y_range = &self.domain.ranges[1];

        // Create spectral element mesh
        let mut mesh = SpectralElementMesh2D::rectangular(
            [x_range.start, x_range.end],
            [y_range.start, y_range.end],
            self.options.nx,
            self.options.ny,
            self.options.order,
        )?;

        // Set boundary conditions
        let conditions = self
            .boundary_conditions
            .iter()
            .map(|bc| match bc.coefficients {
                // Without the derivative, it is a Dirichlet condition.
                Some([a, b, c]) if bc.bc_type == BoundaryConditionType::Robin && b == 0.0 => {
                    if a == 0.0 {
                        return Err(PDEError::BoundaryConditions(
                            "A Robin condition needs a or b not zero".to_string(),
                        ));
                    }
                    Ok(BoundaryCondition {
                        bc_type: BoundaryConditionType::Dirichlet,
                        value: c / a,
                        ..bc.clone()
                    })
                }
                _ => Ok(bc.clone()),
            })
            .collect::<PDEResult<Vec<_>>>()?;
        mesh.set_boundary_conditions(&conditions)?;

        let order = self.options.order;
        let n = order + 1;
        let derivative = legendre_diff_matrix(n);
        let (xi, w) = legendre_points(n);
        // Integrals of the products of derivatives on [-1, 1]
        let products = Array2::from_shape_fn((n, n), |(i, k)| {
            (0..n)
                .map(|q| w[q] * derivative[[q, i]] * derivative[[q, k]])
                .sum::<f64>()
        });

        // The nodes are numbered line by line, so that the nodes of an element are at most
        // `width` apart. `matrix[i][width + j - i]` belongs to the row i and the column j.
        let size = mesh.num_nodes;
        let width = order * (self.options.nx * order + 1) + order;
        let mut matrix = vec![vec![0.0; 2 * width + 1]; size];
        let mut load = Array1::<f64>::zeros(size);

        // ∫ ∇u ∇v = -∫ f v + ∮ v ∂u/∂n
        for element in &mesh.elements {
            let corner = element.vertices[0];
            let half = [
                (element.vertices[1].0 - corner.0) / 2.0,
                (element.vertices[3].1 - corner.1) / 2.0,
            ];
            let node = |i: usize, j: usize| element.node_indices[j * n + i];
            for j in 0..n {
                for i in 0..n {
                    let row = node(i, j);
                    let x = corner.0 + (xi[i] + 1.0) * half[0];
                    let y = corner.1 + (xi[j] + 1.0) * half[1];
                    load[row] -= (self.source_term)(x, y) * w[i] * w[j] * half[0] * half[1];
                    for k in 0..n {
                        matrix[row][width + node(k, j) - row] +=
                            products[[i, k]] * w[j] * half[1] / half[0];
                        matrix[row][width + node(i, k) - row] +=
                            products[[j, k]] * w[i] * half[0] / half[1];
                    }
                }
            }
            for bc in &conditions {
                let side = side(bc);
                if !element
                    .boundary_edges
                    .iter()
                    .any(|edge| (edge.0, edge.1) == side)
                {
                    continue;
                }
                let outward = match bc.location {
                    BoundaryLocation::Lower => -1.0,
                    BoundaryLocation::Upper => 1.0,
                };
                // The derivative along the axis is `value - factor u`.
                let (value, factor) = match (bc.bc_type, bc.coefficients) {
                    (BoundaryConditionType::Neumann, _) => (bc.value, 0.0),
                    (BoundaryConditionType::Robin, Some([a, b, c])) => (c / b, a / b),
                    _ => continue,
                };
                for (k, local) in edge_nodes(side, order).into_iter().enumerate() {
                    let row = element.node_indices[local];
                    let weight = outward * w[k] * half[1 - bc.dimension];
                    load[row] += weight * value;
                    matrix[row][width] += weight * factor;
                }
            }
        }

        let mut given = vec![None; size];
        for (node, kind) in &mesh.boundary_nodes {
            if *kind == BoundaryConditionType::Dirichlet {
                given[*node] = Some(0.0);
            }
        }
        for bc in conditions.iter().rev() {
            if bc.bc_type == BoundaryConditionType::Dirichlet {
                let side = side(bc);
                for element in &mesh.elements {
                    if element
                        .boundary_edges
                        .iter()
                        .any(|edge| (edge.0, edge.1) == side)
                    {
                        for local in edge_nodes(side, order) {
                            given[element.node_indices[local]] = Some(bc.value);
                        }
                    }
                }
            }
        }

        // The given values move to the right-hand side.
        for row in 0..size {
            let columns = row.saturating_sub(width)..(row + width + 1).min(size);
            for column in columns {
                let place = width + column - row;
                match (given[row], given[column]) {
                    (Some(value), _) => {
                        matrix[row][place] = if row == column { 1.0 } else { 0.0 };
                        load[row] = value;
                    }
                    (None, Some(value)) => {
                        load[row] -= matrix[row][place] * value;
                        matrix[row][place] = 0.0;
                    }
                    (None, None) => {}
                }
            }
        }

        let u = solve_band(matrix.clone(), load.clone(), width)?;
        let squares = (0..size).map(|row| {
            let columns = row.saturating_sub(width)..(row + width + 1).min(size);
            let left: f64 = columns.map(|c| matrix[row][width + c - row] * u[c]).sum();
            (left - load[row]).powi(2)
        });
        let residual_norm = (squares.sum::<f64>() / size as f64).sqrt();
        let scale = load.iter().chain(&u).fold(0.0f64, |m, v| m.max(v.abs()));
        if residual_norm.is_nan() || residual_norm > 1e-6 * scale {
            return Err(PDEError::ComputationError(format!(
                "The linear system was not solved: residual {residual_norm}"
            )));
        }

        Ok(SpectralElementResult {
            u,
            nodes: mesh.nodes,
            elements: mesh.elements,
            residual_norm,
            num_iterations: 1, // Direct solve
            computation_time: start_time.elapsed().as_secs_f64(),
            convergence_history: None,
        })
    }
}

/// Elimination for a symmetric band matrix, which keeps the band without pivoting
fn solve_band(mut a: Vec<Vec<f64>>, mut b: Array1<f64>, width: usize) -> PDEResult<Array1<f64>> {
    let n = b.len();
    let before: Vec<f64> = a.iter().map(|row| row[width].abs()).collect();
    for i in 0..n {
        let (upper, lower) = a.split_at_mut(i + 1);
        let pivot_row = &upper[i];
        let pivot = pivot_row[width];
        // Also true for NaN
        if pivot.is_nan() || pivot.abs() <= 1e-11 * before[i] {
            return Err(PDEError::ComputationError(
                "The equations have no unique solution".to_string(),
            ));
        }
        for (k, row) in lower.iter_mut().take(width).enumerate() {
            let shift = width - 1 - k;
            let factor = row[shift] / pivot;
            if factor != 0.0 {
                for (value, above) in row[shift..].iter_mut().zip(&pivot_row[width..]) {
                    *value -= factor * above;
                }
                b[i + 1 + k] -= factor * b[i];
            }
        }
    }
    for i in (0..n).rev() {
        let end = (i + width + 1).min(n);
        let known: f64 = (i + 1..end).map(|j| a[i][width + j - i] * b[j]).sum();
        b[i] = (b[i] - known) / a[i][width];
    }
    Ok(b)
}

impl From<SpectralElementResult> for PDESolution<f64> {
    fn from(result: SpectralElementResult) -> Self {
        // Extract node coordinates for grids
        let mut x_coords = Vec::new();
        let mut y_coords = Vec::new();

        for &(x, y) in &result.nodes {
            x_coords.push(x);
            y_coords.push(y);
        }

        // Create unique sorted x and y coordinates for grid
        x_coords.sort_by(|a, b| a.partial_cmp(b).expect("Operation failed"));
        y_coords.sort_by(|a, b| a.partial_cmp(b).expect("Operation failed"));

        x_coords.dedup_by(|a, b| (*a - *b).abs() < 1e-10);
        y_coords.dedup_by(|a, b| (*a - *b).abs() < 1e-10);

        let grids = vec![Array1::from_vec(x_coords), Array1::from_vec(y_coords)];

        // Create solution values as a 2D array for each grid point
        let mut values = Vec::new();
        let n_points = result.u.len();
        let u_reshaped = result
            .u
            .into_shape_with_order((n_points, 1))
            .expect("Operation failed");
        values.push(u_reshaped);

        // Create solver info
        let info = PDESolverInfo {
            num_iterations: result.num_iterations,
            computation_time: result.computation_time,
            residual_norm: Some(result.residual_norm),
            convergence_history: result.convergence_history,
            method: "Spectral Element Method".to_string(),
        };

        PDESolution {
            grids,
            values,
            error_estimate: None,
            info,
        }
    }
}
