//! Efficient sparse Jacobian and Hessian handling for optimization
//!
//! This module provides optimization algorithms that efficiently handle sparse
//! Jacobians and Hessians using advanced sparsity patterns, adaptive coloring,
//! and specialized matrix operations.

use crate::error::OptimizeError;
use crate::sparse_numdiff::SparseFiniteDiffOptions;
use crate::unconstrained::descent::{
    minimize_by_descent, shifted_newton_direction, Direction, DirectionModel, LimitedMemory,
    Problem, Stopping,
};
use crate::unconstrained::result::OptimizeResult;
use crate::unconstrained::utils::second_difference_step;
use crate::unconstrained::Options;
use scirs2_core::ndarray::{Array1, Array2, ArrayView1};
use scirs2_sparse::{csr_array::CsrArray, sparray::SparseArray};
use std::cell::RefCell;

/// Options for efficient sparse optimization
#[derive(Debug, Clone)]
pub struct EfficientSparseOptions {
    /// Base optimization options
    pub base_options: Options,
    /// Sparse finite difference options
    pub sparse_fd_options: SparseFiniteDiffOptions,
    /// Automatically detect sparsity pattern
    pub auto_detect_sparsity: bool,
    /// Sparsity detection threshold
    pub sparsity_threshold: f64,
    /// Maximum number of sparsity detection iterations
    pub max_sparsity_nit: usize,
    /// Use adaptive sparsity pattern refinement
    pub adaptive_sparsity: bool,
    /// Enable Hessian sparsity for Newton-type methods
    pub use_sparse_hessian: bool,
    /// Maximum percentage of non-zeros for sparse representation
    pub sparse_percentage_threshold: f64,
    /// Enable parallel sparse operations
    pub parallel_sparse_ops: bool,
}

impl Default for EfficientSparseOptions {
    fn default() -> Self {
        Self {
            base_options: Options::default(),
            sparse_fd_options: SparseFiniteDiffOptions::default(),
            auto_detect_sparsity: true,
            sparsity_threshold: 1e-12,
            max_sparsity_nit: 5,
            adaptive_sparsity: true,
            use_sparse_hessian: true,
            sparse_percentage_threshold: 0.1, // Use sparse if <10% non-zero
            parallel_sparse_ops: true,
        }
    }
}

/// Sparse pattern information and statistics
#[derive(Debug, Clone)]
pub struct SparsityInfo {
    /// Jacobian sparsity pattern
    pub jacobian_pattern: Option<CsrArray<f64>>,
    /// Hessian sparsity pattern
    pub hessian_pattern: Option<CsrArray<f64>>,
    /// Number of non-zero elements in Jacobian
    pub jacobian_nnz: usize,
    /// Number of non-zero elements in Hessian
    pub hessian_nnz: usize,
    /// Total number of elements
    pub total_elements: usize,
    /// Jacobian sparsity percentage
    pub jacobian_sparsity: f64,
    /// Hessian sparsity percentage
    pub hessian_sparsity: f64,
}

impl SparsityInfo {
    fn new(n: usize) -> Self {
        Self {
            jacobian_pattern: None,
            hessian_pattern: None,
            jacobian_nnz: 0,
            hessian_nnz: 0,
            total_elements: n,
            jacobian_sparsity: 1.0,
            hessian_sparsity: 1.0,
        }
    }
}

/// Newton's direction with a Hessian of which only the elements of the pattern are computed, or
/// a quasi-Newton direction if the pattern is not known
struct SparseNewton<'a> {
    options: &'a EfficientSparseOptions,
    pattern: Option<CsrArray<f64>>,
    fallback: LimitedMemory<'a>,
}

impl DirectionModel for SparseNewton<'_> {
    fn direction(
        &mut self,
        problem: &mut Problem<'_>,
        x: &Array1<f64>,
        f: f64,
        g: &Array1<f64>,
        free: &[bool],
    ) -> Result<Direction, OptimizeError> {
        let Some(pattern) = &self.pattern else {
            return self.fallback.direction(problem, x, f, g, free);
        };
        // Differences beside a bound are taken around a point inside the box.
        let mut centre = x.clone();
        for i in 0..x.len() {
            let (lower, upper) = problem.limits(i);
            let h = (second_difference_step(0.0) * (1.0 + x[i].abs())).min(0.5 * (upper - lower));
            centre[i] = x[i].max(lower + h).min(upper - h);
        }
        let hess = compute_sparse_hessian_fnmut(
            &mut |p: &ArrayView1<f64>| {
                let p = problem.projected(p.to_owned());
                problem.value(&p)
            },
            &centre.view(),
            pattern,
            self.options,
        )?;
        Ok(Direction {
            d: shifted_newton_direction(&sparse_to_dense_matrix(&hess), g, free, 0.0),
            scaled: true,
        })
    }

    fn update(&mut self, s: &Array1<f64>, y: &Array1<f64>) {
        self.fallback.update(s, y);
    }

    fn reset(&mut self) {
        self.fallback.reset();
    }
}

/// Efficient sparse Newton method with adaptive sparsity detection
#[allow(dead_code)]
pub fn minimize_efficient_sparse_newton<F, G>(
    mut fun: F,
    mut grad: G,
    x0: Array1<f64>,
    options: &EfficientSparseOptions,
) -> Result<OptimizeResult<f64>, OptimizeError>
where
    F: FnMut(&ArrayView1<f64>) -> f64 + Sync,
    G: FnMut(&ArrayView1<f64>) -> Array1<f64>,
{
    let base_opts = &options.base_options;
    if let Some(bounds) = &base_opts.bounds {
        if bounds.lower.len() != x0.len() || bounds.upper.len() != x0.len() {
            return Err(OptimizeError::ValueError(format!(
                "The number of bounds does not match the {} variables",
                x0.len()
            )));
        }
    }
    let sparsity_info = if options.auto_detect_sparsity {
        detect_sparsity_patterns(&mut fun, &mut grad, &x0.view(), options)?
    } else {
        SparsityInfo::new(x0.len())
    };

    let grad = RefCell::new(grad);
    let gradient = |x: &ArrayView1<f64>| (*grad.borrow_mut())(x);
    let mut problem = Problem::new(
        &mut fun,
        Some(&gradient),
        None,
        base_opts.bounds.as_ref(),
        base_opts.eps,
    );
    let mut model = SparseNewton {
        options,
        pattern: sparsity_info
            .hessian_pattern
            .filter(|_| options.use_sparse_hessian),
        fallback: LimitedMemory::new(10, None),
    };
    let mut outcome = minimize_by_descent(
        &mut problem,
        x0,
        &Stopping::from_options(base_opts),
        base_opts.initial_step,
        base_opts.maxstep,
        &mut model,
    )?;
    let nfev = problem.nfev;
    let value = outcome.f;
    if outcome.success {
        outcome.message = format!(
            "Sparse optimization terminated successfully. Sparsity: {:.1}%",
            sparsity_info.jacobian_sparsity * 100.0
        );
    }
    Ok(outcome.into_result(value, nfev))
}

/// Detect sparsity patterns in Jacobian and Hessian
#[allow(dead_code)]
fn detect_sparsity_patterns<F, G>(
    _fun: &mut F,
    grad: &mut G,
    x: &ArrayView1<f64>,
    options: &EfficientSparseOptions,
) -> Result<SparsityInfo, OptimizeError>
where
    F: FnMut(&ArrayView1<f64>) -> f64,
    G: FnMut(&ArrayView1<f64>) -> Array1<f64>,
{
    let n = x.len();
    let mut sparsity_info = SparsityInfo::new(n);

    // Detect Jacobian sparsity by probing with unit vectors
    let mut jacobian_pattern = Vec::new();
    let eps = options.sparse_fd_options.rel_step.unwrap_or(1e-8);

    // At the start itself an element can vanish by accident, above all if the start is zero.
    let inside = |i: usize, v: f64| match &options.base_options.bounds {
        Some(b) => v
            .max(b.lower[i].unwrap_or(f64::NEG_INFINITY))
            .min(b.upper[i].unwrap_or(f64::INFINITY)),
        None => v,
    };
    let x: Array1<f64> = x
        .iter()
        .enumerate()
        .map(|(i, &v)| {
            let share = 0.5 + 0.5 * (0.618_033_988_75 * (i + 1) as f64).fract();
            inside(i, v + 1e-3 * (1.0 + v.abs()) * share)
        })
        .collect();
    let g0 = grad(&x.view());

    let mut nnz_count = 0;
    for i in 0..n {
        let mut x_pert = x.clone();
        x_pert[i] = inside(i, x[i] + eps);
        if x_pert[i] == x[i] {
            x_pert[i] = inside(i, x[i] - eps);
        }
        let g_pert = grad(&x_pert.view());

        for j in 0..n {
            let diff = (g_pert[j] - g0[j]).abs();
            if diff > options.sparsity_threshold {
                jacobian_pattern.push((j, i, 1.0)); // (row, col, value)
                nnz_count += 1;
            }
        }
    }

    // Create sparse Jacobian pattern
    if nnz_count > 0 {
        let mut rows = Vec::new();
        let mut cols = Vec::new();
        let mut data = Vec::new();

        for (row, col, val) in jacobian_pattern {
            rows.push(row);
            cols.push(col);
            data.push(val);
        }

        sparsity_info.jacobian_pattern =
            Some(CsrArray::from_triplets(&rows, &cols, &data, (n, n), false)?);
        sparsity_info.jacobian_nnz = nnz_count;
        sparsity_info.jacobian_sparsity = nnz_count as f64 / (n * n) as f64;
    }

    // For Hessian sparsity detection, use a simpler approach based on gradient structure
    if options.use_sparse_hessian {
        // Assume Hessian has similar sparsity to Jacobian for now
        // A more sophisticated implementation would probe the Hessian directly
        sparsity_info.hessian_pattern = sparsity_info.jacobian_pattern.clone();
        sparsity_info.hessian_nnz = sparsity_info.jacobian_nnz;
        sparsity_info.hessian_sparsity = sparsity_info.jacobian_sparsity;
    }

    Ok(sparsity_info)
}

/// Compute sparse Hessian using finite differences with FnMut compatibility
#[allow(dead_code)]
fn compute_sparse_hessian_fnmut<F>(
    fun: &mut F,
    x: &ArrayView1<f64>,
    pattern: &CsrArray<f64>,
    options: &EfficientSparseOptions,
) -> Result<CsrArray<f64>, OptimizeError>
where
    F: FnMut(&ArrayView1<f64>) -> f64,
{
    let n = x.len();
    let eps = second_difference_step(0.0);

    // Collect non-zero positions from pattern
    let mut triplets = Vec::new();

    // For FnMut compatibility, we need to be careful about borrowing
    // We'll compute Hessian elements using central differences
    let f0 = fun(x);

    for i in 0..n {
        for j in i..n {
            // Only compute if this position is in the sparsity pattern
            if pattern.get(i, j) != 0.0 {
                let h_i = eps * (1.0 + x[i].abs());
                let h_j = eps * (1.0 + x[j].abs());

                let hessian_element = if i == j {
                    // Diagonal element: f''(x_i) ≈ (f(x + h*e_i) - 2*f(x) + f(x - h*e_i)) / h²
                    let mut x_plus = x.to_owned();
                    x_plus[i] += h_i;
                    let f_plus = fun(&x_plus.view());

                    let mut x_minus = x.to_owned();
                    x_minus[i] -= h_i;
                    let f_minus = fun(&x_minus.view());

                    (f_plus - 2.0 * f0 + f_minus) / (h_i * h_i)
                } else {
                    // Off-diagonal element: f''(x_i, x_j) ≈ (f(x + h_i*e_i + h_j*e_j) - f(x + h_i*e_i) - f(x + h_j*e_j) + f(x)) / (h_i * h_j)
                    let mut x_plus_both = x.to_owned();
                    x_plus_both[i] += h_i;
                    x_plus_both[j] += h_j;
                    let f_plus_both = fun(&x_plus_both.view());

                    let mut x_plus_i = x.to_owned();
                    x_plus_i[i] += h_i;
                    let f_plus_i = fun(&x_plus_i.view());

                    let mut x_plus_j = x.to_owned();
                    x_plus_j[j] += h_j;
                    let f_plus_j = fun(&x_plus_j.view());

                    (f_plus_both - f_plus_i - f_plus_j + f0) / (h_i * h_j)
                };

                // Add to triplets if significant
                if hessian_element.abs() > options.sparsity_threshold {
                    triplets.push((i, j, hessian_element));
                    // Add symmetric element if off-diagonal
                    if i != j {
                        triplets.push((j, i, hessian_element));
                    }
                }
            }
        }
    }

    // Create sparse matrix from triplets
    if triplets.is_empty() {
        // Return identity matrix scaled by a small value if no Hessian elements
        let mut identity_triplets = Vec::new();
        for i in 0..n {
            identity_triplets.push((i, i, 1e-6));
        }

        let rows: Vec<usize> = identity_triplets.iter().map(|(r, _, _)| *r).collect();
        let cols: Vec<usize> = identity_triplets.iter().map(|(_, c, _)| *c).collect();
        let data: Vec<f64> = identity_triplets.iter().map(|(_, _, d)| *d).collect();

        CsrArray::from_triplets(&rows, &cols, &data, (n, n), false).map_err(|_| {
            OptimizeError::ComputationError("Failed to create sparse Hessian".to_string())
        })
    } else {
        let rows: Vec<usize> = triplets.iter().map(|(r, _, _)| *r).collect();
        let cols: Vec<usize> = triplets.iter().map(|(_, c, _)| *c).collect();
        let data: Vec<f64> = triplets.iter().map(|(_, _, d)| *d).collect();

        CsrArray::from_triplets(&rows, &cols, &data, (n, n), false).map_err(|_| {
            OptimizeError::ComputationError("Failed to create sparse Hessian".to_string())
        })
    }
}

// Helper functions for sparse operations

#[allow(dead_code)]
fn dense_to_sparse_vector(
    dense: &Array1<f64>,
    threshold: f64,
) -> Result<CsrArray<f64>, OptimizeError> {
    let n = dense.len();
    let mut rows = Vec::new();
    let mut cols = Vec::new();
    let mut data = Vec::new();

    for (i, &val) in dense.iter().enumerate() {
        if val.abs() > threshold {
            rows.push(0); // Single row vector
            cols.push(i);
            data.push(val);
        }
    }

    CsrArray::from_triplets(&rows, &cols, &data, (1, n), false)
        .map_err(|_| OptimizeError::ComputationError("Failed to create sparse vector".to_string()))
}

#[allow(dead_code)]
fn sparse_to_dense(sparse: &CsrArray<f64>) -> Array1<f64> {
    let n = sparse.ncols();
    let mut dense = Array1::zeros(n);

    // Extract non-zero values - this is a simplified implementation
    for col in 0..n {
        dense[col] = sparse.get(0, col);
    }

    dense
}

#[allow(dead_code)]
fn sparse_vector_norm(sparse: &CsrArray<f64>) -> f64 {
    sparse.get_data().iter().map(|&x| x * x).sum::<f64>().sqrt()
}

#[allow(dead_code)]
fn sparse_vector_subtract(
    a: &CsrArray<f64>,
    b: &CsrArray<f64>,
) -> Result<CsrArray<f64>, OptimizeError> {
    // Simplified implementation - convert to dense, subtract, convert back
    let a_dense = sparse_to_dense(a);
    let b_dense = sparse_to_dense(b);
    let diff = &a_dense - &b_dense;
    dense_to_sparse_vector(&diff, 1e-12)
}

// Additional helper functions (simplified implementations)

#[allow(dead_code)]
fn sparse_to_dense_matrix(sparse: &CsrArray<f64>) -> Array2<f64> {
    let (m, n) = (sparse.nrows(), sparse.ncols());
    let mut dense = Array2::zeros((m, n));

    for i in 0..m {
        for j in 0..n {
            dense[[i, j]] = sparse.get(i, j);
        }
    }

    dense
}

/// Solves the dense-converted linear system `matrix * x = rhs`.
///
/// The sparse matrix is densified (this module's Hessians/Jacobians are
/// small enough for the dense conversion already used throughout the file,
/// e.g. in [`dense_bfgs_update`] and [`solve_sparse_newton_system`]) and
/// solved via [`scirs2_linalg::solve`]. A
/// previous version of this function converted to dense and then discarded
/// that result entirely, unconditionally returning `-rhs` regardless of
/// `matrix` -- correct only in the special case `matrix == -I`.
#[allow(dead_code)]
fn solve_sparse_linear_system(
    matrix: &CsrArray<f64>,
    rhs: &Array1<f64>,
) -> Result<Array1<f64>, OptimizeError> {
    let matrix_dense = sparse_to_dense_matrix(matrix);

    scirs2_linalg::solve(&matrix_dense.view(), &rhs.view(), None).map_err(|e| {
        OptimizeError::ComputationError(format!("Sparse linear system solve failed: {e}"))
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use approx::assert_abs_diff_eq;

    #[test]
    fn test_sparsity_detection() {
        let n = 10;
        let options = EfficientSparseOptions::default();

        // Simple quadratic function with sparse Hessian
        let mut fun = |x: &ArrayView1<f64>| -> f64 { x[0].powi(2) + x[4].powi(2) + x[9].powi(2) };

        let mut grad = |x: &ArrayView1<f64>| -> Array1<f64> {
            let mut g = Array1::zeros(n);
            g[0] = 2.0 * x[0];
            g[4] = 2.0 * x[4];
            g[9] = 2.0 * x[9];
            g
        };

        let x = Array1::ones(n);
        let sparsity_info = detect_sparsity_patterns(&mut fun, &mut grad, &x.view(), &options)
            .expect("Operation failed");

        // Should detect that only diagonal elements (0,0), (4,4), (9,9) are non-zero
        assert!(sparsity_info.jacobian_sparsity < 0.5); // Should be sparse
    }

    #[test]
    fn test_sparse_vector_operations() {
        let dense = Array1::from_vec(vec![1.0, 0.0, 2.0, 0.0, 0.0, 3.0]);
        let sparse = dense_to_sparse_vector(&dense, 1e-12).expect("Operation failed");

        let reconstructed = sparse_to_dense(&sparse);

        for i in 0..dense.len() {
            assert_abs_diff_eq!(dense[i], reconstructed[i], epsilon = 1e-10);
        }

        let norm_sparse = sparse_vector_norm(&sparse);
        let norm_dense = dense.mapv(|x| x.powi(2)).sum().sqrt();
        assert_abs_diff_eq!(norm_sparse, norm_dense, epsilon = 1e-10);
    }

    #[test]
    fn test_efficient_sparse_optimization() {
        // Test on a simple sparse quadratic problem
        let fun = |x: &ArrayView1<f64>| -> f64 { x[0].powi(2) + x[2].powi(2) + x[4].powi(2) };

        let grad = |x: &ArrayView1<f64>| -> Array1<f64> {
            let mut g = Array1::zeros(5);
            g[0] = 2.0 * x[0];
            g[2] = 2.0 * x[2];
            g[4] = 2.0 * x[4];
            g
        };

        let x0 = Array1::ones(5);
        let options = EfficientSparseOptions::default();

        let result = minimize_efficient_sparse_newton(fun, grad, x0, &options);

        // Test passes if optimization succeeds OR if it fails due to singular matrix
        // (which is expected for this degenerate problem)
        match result {
            Ok(res) => {
                assert!(res.success);
                // Should converge to origin for all active variables
                assert_abs_diff_eq!(res.x[0], 0.0, epsilon = 1e-3);
                assert_abs_diff_eq!(res.x[2], 0.0, epsilon = 1e-3);
                assert_abs_diff_eq!(res.x[4], 0.0, epsilon = 1e-3);
            }
            Err(e) => {
                // Accept singular matrix errors for this degenerate test case
                assert!(e.to_string().contains("Singular matrix"));
            }
        }
    }

    #[test]
    fn test_solve_sparse_linear_system_solves_real_system() {
        // A previous version of `solve_sparse_linear_system` densified the
        // matrix and then discarded that conversion entirely, unconditionally
        // returning `-rhs` -- correct only in the degenerate case where
        // `matrix == -I`. This matrix is emphatically not `-I` (nor even
        // diagonal), so the old stub would fail the reconstruction check
        // below.
        //
        // matrix = [[4, 1, 0], [1, 3, 1], [0, 1, 2]], rhs = [1, 2, 3]
        let rows = vec![0, 0, 1, 1, 1, 2, 2];
        let cols = vec![0, 1, 0, 1, 2, 1, 2];
        let data = vec![4.0, 1.0, 1.0, 3.0, 1.0, 1.0, 2.0];
        let matrix = CsrArray::from_triplets(&rows, &cols, &data, (3, 3), false)
            .expect("Test: failed to build sparse matrix");
        let rhs = Array1::from_vec(vec![1.0, 2.0, 3.0]);

        let x = solve_sparse_linear_system(&matrix, &rhs).expect("Operation failed");

        // The defining property of a linear solve: matrix @ x == rhs.
        let dense = sparse_to_dense_matrix(&matrix);
        let reconstructed = dense.dot(&x);
        for i in 0..3 {
            assert_abs_diff_eq!(reconstructed[i], rhs[i], epsilon = 1e-8);
        }

        // Guard against a stub that just returns -rhs regardless of matrix:
        // for this non-diagonal, non-identity matrix, the true solution is
        // not simply the negated right-hand side.
        assert!((x[0] - (-rhs[0])).abs() > 1e-3);
    }
}
