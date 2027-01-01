//! Unified sparse eigenvalue interface
//!
//! This module provides a single entry point for computing eigenvalues and
//! eigenvectors of large sparse matrices, automatically selecting the best
//! algorithm based on matrix properties.
//!
//! # Supported Backends
//!
//! - **LOBPCG**: Locally Optimal Block Preconditioned Conjugate Gradient.
//!   Best for SPD matrices when the smallest/largest eigenvalues are needed.
//! - **IRAM**: Implicitly Restarted Arnoldi Method. Best for general
//!   (non-symmetric) matrices or when interior eigenvalues are needed.
//! - **Thick-Restart Lanczos**: Best for symmetric matrices with moderate
//!   dimension Krylov subspace.
//!
//! # Shift-and-Invert
//!
//! For computing eigenvalues near a given target sigma, the module provides
//! a shift-and-invert wrapper that transforms the problem so that eigenvalues
//! near sigma become the dominant (largest magnitude) eigenvalues of the
//! shifted-and-inverted operator (A - sigma I)^{-1}.
//!
//! # Spectral Transformations
//!
//! - **Standard**: Compute eigenvalues of A directly
//! - **Shift-Invert**: Compute eigenvalues of (A - sigma I)^{-1}
//! - **Buckling**: Compute eigenvalues of (K - sigma KG)^{-1} K
//! - **Cayley**: Compute eigenvalues of (A - sigma I)^{-1}(A + sigma I)
//!
//! # References
//!
//! - Lehoucq, R.B., Sorensen, D.C., & Yang, C. (1998). "ARPACK Users' Guide".
//!   SIAM.
//! - Knyazev, A.V. (2001). "Toward the optimal preconditioned eigensolver:
//!   LOBPCG". SIAM J. Sci. Comput.

use crate::csr::CsrMatrix;
use crate::direct_solver::sparse_lu_solve;
use crate::error::{SparseError, SparseResult};
use crate::iterative_solvers::Preconditioner;
use crate::krylov::{self, IramConfig, KrylovEigenResult, ThickRestartLanczosConfig};
use crate::lobpcg::{self, EigenTarget, LobpcgConfig, LobpcgResult};
use scirs2_core::ndarray::{Array1, Array2};
use scirs2_core::numeric::{Float, NumAssign, SparseElement};
use std::fmt::Debug;
use std::iter::Sum;

// ---------------------------------------------------------------------------
// Eigenvalue target specification
// ---------------------------------------------------------------------------

/// Which eigenvalues to compute.
#[derive(Debug, Clone, Default)]
pub enum EigenvalueTarget {
    /// Smallest algebraic eigenvalues (only meaningful for symmetric matrices).
    SmallestAlgebraic,
    /// Largest algebraic eigenvalues (only meaningful for symmetric matrices).
    LargestAlgebraic,
    /// Smallest magnitude eigenvalues (closest to zero).
    SmallestMagnitude,
    /// Largest magnitude eigenvalues.
    #[default]
    LargestMagnitude,
    /// Eigenvalues nearest to a given shift sigma.
    NearestTo(f64),
}

// ---------------------------------------------------------------------------
// Method selection
// ---------------------------------------------------------------------------

/// Which eigenvalue algorithm to use.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum EigenMethod {
    /// Automatically select based on matrix properties and target.
    #[default]
    Auto,
    /// LOBPCG (symmetric matrices, smallest/largest eigenvalues).
    Lobpcg,
    /// Implicitly Restarted Arnoldi (general matrices).
    Iram,
    /// Thick-Restart Lanczos (symmetric matrices).
    ThickRestartLanczos,
}

/// Spectral transformation to apply.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum SpectralTransform {
    /// No transformation: compute eigenvalues of A.
    #[default]
    Standard,
    /// Shift-and-invert: eigenvalues of (A - sigma I)^{-1}.
    ShiftInvert,
    /// Cayley: eigenvalues of (A - sigma I)^{-1}(A + sigma I).
    Cayley,
}

// ---------------------------------------------------------------------------
// Configuration
// ---------------------------------------------------------------------------

/// Configuration for the unified sparse eigenvalue solver.
#[derive(Debug, Clone)]
pub struct SparseEigenConfig {
    /// Number of eigenvalues to compute.
    pub n_eigenvalues: usize,
    /// Which eigenvalues to target.
    pub target: EigenvalueTarget,
    /// Which method to use (Auto selects automatically).
    pub method: EigenMethod,
    /// Whether the matrix is known to be symmetric.
    pub symmetric: bool,
    /// Maximum iterations / restarts.
    pub max_iter: usize,
    /// Convergence tolerance.
    pub tol: f64,
    /// Krylov subspace dimension (for IRAM / Lanczos).
    pub krylov_dim: Option<usize>,
    /// Whether to print convergence information.
    pub verbose: bool,
}

impl Default for SparseEigenConfig {
    fn default() -> Self {
        Self {
            n_eigenvalues: 6,
            target: EigenvalueTarget::LargestMagnitude,
            method: EigenMethod::Auto,
            symmetric: false,
            max_iter: 300,
            tol: 1e-8,
            krylov_dim: None,
            verbose: false,
        }
    }
}

// ---------------------------------------------------------------------------
// Unified result type
// ---------------------------------------------------------------------------

/// Unified eigenvalue decomposition result.
#[derive(Debug, Clone)]
pub struct SparseEigenResult<F> {
    /// Computed eigenvalues.
    pub eigenvalues: Array1<F>,
    /// Corresponding eigenvectors (column-wise).
    pub eigenvectors: Array2<F>,
    /// Number of converged eigenpairs.
    pub n_converged: usize,
    /// Whether all requested eigenpairs converged.
    pub converged: bool,
    /// Residual norms for each eigenpair (||A*v - lambda*v||).
    pub residual_norms: Vec<F>,
    /// Total number of iterations / restarts.
    pub iterations: usize,
    /// Total number of matrix-vector products.
    pub matvec_count: usize,
    /// Which method was actually used.
    pub method_used: EigenMethod,
}

// ---------------------------------------------------------------------------
// Main entry point
// ---------------------------------------------------------------------------

/// Compute eigenvalues and eigenvectors of a sparse matrix.
///
/// This is the primary entry point. It selects the best algorithm based
/// on the configuration and matrix properties.
///
/// # Arguments
///
/// * `matrix` - Square sparse matrix in CSR format
/// * `config` - Solver configuration
/// * `preconditioner` - Optional preconditioner (used by LOBPCG)
///
/// # Returns
///
/// `SparseEigenResult` with eigenvalues, eigenvectors, and convergence info.
pub fn sparse_eig<F>(
    matrix: &CsrMatrix<F>,
    config: &SparseEigenConfig,
    preconditioner: Option<&dyn Preconditioner<F>>,
) -> SparseResult<SparseEigenResult<F>>
where
    F: Float + NumAssign + Sum + SparseElement + Debug + 'static,
{
    let (m, n) = matrix.shape();
    if m != n {
        return Err(SparseError::ValueError(
            "Eigenvalue computation requires a square matrix".to_string(),
        ));
    }
    if config.n_eigenvalues == 0 {
        return Err(SparseError::ValueError(
            "n_eigenvalues must be > 0".to_string(),
        ));
    }
    if config.n_eigenvalues > m {
        return Err(SparseError::ValueError(format!(
            "n_eigenvalues ({}) must be <= matrix dimension ({m})",
            config.n_eigenvalues
        )));
    }

    // Handle shift-and-invert for NearestTo targets
    if let EigenvalueTarget::NearestTo(sigma) = config.target {
        return shift_invert_eig(matrix, sigma, config, preconditioner);
    }

    // Select method
    if select_method(config, preconditioner.is_some()) == EigenMethod::Lobpcg {
        return run_lobpcg(matrix, config, preconditioner);
    }
    let which = match &config.target {
        EigenvalueTarget::LargestMagnitude => krylov::WhichEigenvalues::LargestMagnitude,
        EigenvalueTarget::SmallestMagnitude => krylov::WhichEigenvalues::SmallestMagnitude,
        EigenvalueTarget::LargestAlgebraic => krylov::WhichEigenvalues::LargestReal,
        EigenvalueTarget::SmallestAlgebraic => krylov::WhichEigenvalues::SmallestReal,
        EigenvalueTarget::NearestTo(_) => krylov::WhichEigenvalues::NearShift,
    };
    run_krylov(matrix, config, which, None)
}

/// Convenience function: compute eigenvalues of a symmetric matrix.
///
/// Automatically sets `symmetric = true` and uses the best symmetric solver.
pub fn sparse_eigsh<F>(
    matrix: &CsrMatrix<F>,
    n_eigenvalues: usize,
    target: EigenvalueTarget,
    tol: Option<f64>,
    preconditioner: Option<&dyn Preconditioner<F>>,
) -> SparseResult<SparseEigenResult<F>>
where
    F: Float + NumAssign + Sum + SparseElement + Debug + 'static,
{
    let config = SparseEigenConfig {
        n_eigenvalues,
        target,
        symmetric: true,
        tol: tol.unwrap_or(1e-8),
        ..Default::default()
    };
    sparse_eig(matrix, &config, preconditioner)
}

/// Convenience function: compute eigenvalues of a general (possibly non-symmetric) matrix.
pub fn sparse_eigs<F>(
    matrix: &CsrMatrix<F>,
    n_eigenvalues: usize,
    target: EigenvalueTarget,
    tol: Option<f64>,
) -> SparseResult<SparseEigenResult<F>>
where
    F: Float + NumAssign + Sum + SparseElement + Debug + 'static,
{
    let config = SparseEigenConfig {
        n_eigenvalues,
        target,
        symmetric: false,
        tol: tol.unwrap_or(1e-8),
        ..Default::default()
    };
    sparse_eig(matrix, &config, None)
}

// ---------------------------------------------------------------------------
// Shift-and-invert
// ---------------------------------------------------------------------------

/// Compute eigenvalues nearest to sigma using shift-and-invert.
///
/// Transforms the problem: instead of computing eigenvalues of A,
/// we compute eigenvalues of (A - sigma I)^{-1}. The eigenvalues
/// of A nearest to sigma correspond to the largest magnitude eigenvalues
/// of the shifted-inverted operator.
pub fn shift_invert_eig<F>(
    matrix: &CsrMatrix<F>,
    sigma: f64,
    config: &SparseEigenConfig,
    _preconditioner: Option<&dyn Preconditioner<F>>,
) -> SparseResult<SparseEigenResult<F>>
where
    F: Float + NumAssign + Sum + SparseElement + Debug + 'static,
{
    run_krylov(
        matrix,
        config,
        krylov::WhichEigenvalues::NearShift,
        Some(sigma),
    )
}

/// Build the matrix (A - sigma * I) in CSR format.
fn build_shifted_matrix<F>(matrix: &CsrMatrix<F>, sigma: F) -> SparseResult<CsrMatrix<F>>
where
    F: Float + NumAssign + Sum + SparseElement + Debug + 'static,
{
    let n = matrix.rows();
    let (rows_orig, cols_orig, data_orig) = matrix.get_triplets();

    let mut rows = rows_orig;
    let mut cols = cols_orig;
    let mut data = data_orig;

    // Track which diagonal entries exist
    let mut has_diag = vec![false; n];
    for (idx, (&r, &c)) in rows.iter().zip(cols.iter()).enumerate() {
        if r == c {
            has_diag[r] = true;
            data[idx] -= sigma;
        }
    }

    // Add diagonal entries that don't exist in the original matrix
    for i in 0..n {
        if !has_diag[i] {
            rows.push(i);
            cols.push(i);
            data.push(-sigma);
        }
    }

    CsrMatrix::new(data, rows, cols, (n, n))
}

// ---------------------------------------------------------------------------
// Residual computation
// ---------------------------------------------------------------------------

/// Compute residual norms ||A*v_i - lambda_i * v_i|| for each eigenpair.
pub fn compute_residuals<F>(
    matrix: &CsrMatrix<F>,
    eigenvalues: &Array1<F>,
    eigenvectors: &Array2<F>,
) -> SparseResult<Vec<F>>
where
    F: Float + NumAssign + Sum + SparseElement + Debug + 'static,
{
    let n = matrix.rows();
    let k = eigenvalues.len();
    let mut residuals = Vec::with_capacity(k);

    for j in 0..k {
        // Extract eigenvector j
        let mut v = vec![F::sparse_zero(); n];
        for i in 0..n {
            v[i] = eigenvectors[[i, j]];
        }

        // Compute Av
        let av = csr_matvec(matrix, &v)?;

        // Compute ||Av - lambda * v||
        let lambda = eigenvalues[j];
        let mut norm_sq = F::sparse_zero();
        for i in 0..n {
            let diff = av[i] - lambda * v[i];
            norm_sq += diff * diff;
        }
        residuals.push(norm_sq.sqrt());
    }

    Ok(residuals)
}

/// Check if all eigenpairs satisfy the residual tolerance.
pub fn check_eigenpairs<F>(
    matrix: &CsrMatrix<F>,
    eigenvalues: &Array1<F>,
    eigenvectors: &Array2<F>,
    tol: F,
) -> SparseResult<bool>
where
    F: Float + NumAssign + Sum + SparseElement + Debug + 'static,
{
    let residuals = compute_residuals(matrix, eigenvalues, eigenvectors)?;
    Ok(residuals.iter().all(|&r| r < tol))
}

// ---------------------------------------------------------------------------
// Spectral transformation helpers
// ---------------------------------------------------------------------------

/// Apply Cayley transformation: (A - sigma I)^{-1} * (A + sigma I) * v.
///
/// Useful for computing interior eigenvalues of symmetric matrices.
pub fn cayley_transform_matvec<F>(
    matrix: &CsrMatrix<F>,
    sigma: f64,
    v: &[F],
) -> SparseResult<Vec<F>>
where
    F: Float + NumAssign + Sum + SparseElement + Debug + 'static,
{
    let n = matrix.rows();
    let sigma_f = F::from(sigma)
        .ok_or_else(|| SparseError::ValueError("Failed to convert sigma".to_string()))?;

    // Compute (A + sigma I) * v
    let av = csr_matvec(matrix, v)?;
    let mut rhs = vec![F::sparse_zero(); n];
    for i in 0..n {
        rhs[i] = av[i] + sigma_f * v[i];
    }

    // Solve (A - sigma I) * result = rhs
    let shifted = build_shifted_matrix(matrix, sigma_f)?;
    sparse_lu_solve(&shifted, &rhs)
}

// ---------------------------------------------------------------------------
// Internal: method selection
// ---------------------------------------------------------------------------

fn select_method(config: &SparseEigenConfig, preconditioned: bool) -> EigenMethod {
    if config.method != EigenMethod::Auto {
        return config.method;
    }
    let at_an_end = matches!(
        config.target,
        EigenvalueTarget::SmallestAlgebraic | EigenvalueTarget::LargestAlgebraic
    );
    if !config.symmetric {
        EigenMethod::Iram
    } else if at_an_end && preconditioned {
        EigenMethod::Lobpcg
    } else {
        // Without a preconditioner it needs fewer products than LOBPCG.
        EigenMethod::ThickRestartLanczos
    }
}

// ---------------------------------------------------------------------------
// Internal: run individual backends
// ---------------------------------------------------------------------------

/// LOBPCG finds the eigenvalues at one end of the spectrum; the other targets
/// are derived from that.
fn run_lobpcg<F>(
    matrix: &CsrMatrix<F>,
    config: &SparseEigenConfig,
    preconditioner: Option<&dyn Preconditioner<F>>,
) -> SparseResult<SparseEigenResult<F>>
where
    F: Float + NumAssign + Sum + SparseElement + Debug + 'static,
{
    let run = |target: EigenTarget| {
        let lobpcg_config = LobpcgConfig {
            block_size: config.n_eigenvalues,
            max_iter: config.max_iter,
            tol: config.tol,
            target,
            locking: true,
            verbose: config.verbose,
        };
        lobpcg::lobpcg(matrix, &lobpcg_config, preconditioner, None).map(convert_lobpcg_result)
    };
    match &config.target {
        EigenvalueTarget::SmallestAlgebraic => run(EigenTarget::Smallest),
        EigenvalueTarget::LargestAlgebraic => run(EigenTarget::Largest),
        EigenvalueTarget::SmallestMagnitude => {
            let result = run(EigenTarget::Smallest)?;
            if result.eigenvalues.iter().any(|&v| v < F::sparse_zero()) {
                return Err(SparseError::ValueError(
                    "LOBPCG finds the eigenvalues of the smallest modulus of positive \
                     semidefinite matrices only; use another method"
                        .to_string(),
                ));
            }
            Ok(result)
        }
        EigenvalueTarget::LargestMagnitude => {
            let (high, low) = (run(EigenTarget::Largest)?, run(EigenTarget::Smallest)?);
            Ok(largest_magnitude(&high, &low, config.n_eigenvalues))
        }
        EigenvalueTarget::NearestTo(_) => Err(SparseError::ValueError(
            "LOBPCG cannot find interior eigenvalues".to_string(),
        )),
    }
}

/// The eigenpairs of the largest modulus from both ends of the spectrum.
fn largest_magnitude<F: Float + SparseElement>(
    high: &SparseEigenResult<F>,
    low: &SparseEigenResult<F>,
    k: usize,
) -> SparseEigenResult<F> {
    let mut candidates: Vec<(&SparseEigenResult<F>, usize)> = Vec::new();
    for source in [high, low] {
        for i in 0..source.eigenvalues.len() {
            // In a small matrix both ends can contain the same pair.
            let known = candidates.iter().any(|&(other, j)| {
                let overlap = other
                    .eigenvectors
                    .column(j)
                    .iter()
                    .zip(source.eigenvectors.column(i))
                    .fold(F::sparse_zero(), |s, (&x, &y)| s + x * y);
                overlap.abs() > F::epsilon().sqrt().sqrt()
            });
            if !known {
                candidates.push((source, i));
            }
        }
    }
    candidates.sort_by(|a, b| {
        let modulus = |c: &(&SparseEigenResult<F>, usize)| c.0.eigenvalues[c.1].abs();
        modulus(b)
            .partial_cmp(&modulus(a))
            .unwrap_or(std::cmp::Ordering::Equal)
    });
    candidates.truncate(k);
    let converged = high.converged && low.converged;
    SparseEigenResult {
        eigenvalues: candidates.iter().map(|c| c.0.eigenvalues[c.1]).collect(),
        eigenvectors: Array2::from_shape_fn(
            (high.eigenvectors.nrows(), candidates.len()),
            |(i, j)| candidates[j].0.eigenvectors[[i, candidates[j].1]],
        ),
        n_converged: if converged {
            candidates.len()
        } else {
            high.n_converged.min(low.n_converged).min(candidates.len())
        },
        converged,
        residual_norms: candidates.iter().map(|c| c.0.residual_norms[c.1]).collect(),
        iterations: high.iterations + low.iterations,
        matvec_count: 0,
        method_used: EigenMethod::Lobpcg,
    }
}

fn run_krylov<F>(
    matrix: &CsrMatrix<F>,
    config: &SparseEigenConfig,
    which: krylov::WhichEigenvalues,
    shift: Option<f64>,
) -> SparseResult<SparseEigenResult<F>>
where
    F: Float + NumAssign + Sum + SparseElement + Debug + 'static,
{
    let k = config.n_eigenvalues;
    let dimension = config.krylov_dim.unwrap_or((2 * k + 1).max(20)).max(k + 2);
    let symmetric = match config.method {
        EigenMethod::Iram => false,
        EigenMethod::ThickRestartLanczos => true,
        _ => config.symmetric,
    };
    if symmetric {
        let lanczos_config = ThickRestartLanczosConfig {
            n_eigenvalues: k,
            max_basis_size: dimension,
            max_restarts: config.max_iter,
            tol: config.tol,
            which,
            shift,
            verbose: config.verbose,
        };
        let result = krylov::thick_restart_lanczos(matrix, &lanczos_config, None)?;
        Ok(convert_krylov_result(
            result,
            EigenMethod::ThickRestartLanczos,
        ))
    } else {
        let iram_config = IramConfig {
            n_eigenvalues: k,
            krylov_dim: dimension,
            max_restarts: config.max_iter,
            tol: config.tol,
            which,
            harmonic_ritz: false,
            shift,
            verbose: config.verbose,
        };
        let result = krylov::iram(matrix, &iram_config, None)?;
        Ok(convert_krylov_result(result, EigenMethod::Iram))
    }
}

// ---------------------------------------------------------------------------
// Result conversion helpers
// ---------------------------------------------------------------------------

fn convert_lobpcg_result<F: Float + SparseElement>(
    result: LobpcgResult<F>,
) -> SparseEigenResult<F> {
    SparseEigenResult {
        eigenvalues: result.eigenvalues,
        eigenvectors: result.eigenvectors,
        n_converged: result.n_converged,
        converged: result.converged,
        residual_norms: result.residual_norms,
        iterations: result.iterations,
        matvec_count: 0, // LOBPCG doesn't track this separately
        method_used: EigenMethod::Lobpcg,
    }
}

fn convert_krylov_result<F: Float + SparseElement>(
    result: KrylovEigenResult<F>,
    method: EigenMethod,
) -> SparseEigenResult<F> {
    SparseEigenResult {
        eigenvalues: result.eigenvalues,
        eigenvectors: result.eigenvectors,
        n_converged: result.n_converged,
        converged: result.converged,
        residual_norms: result.residual_norms,
        iterations: result.restarts,
        matvec_count: result.matvec_count,
        method_used: method,
    }
}

// ---------------------------------------------------------------------------
// Internal helper: sparse matvec
// ---------------------------------------------------------------------------

fn csr_matvec<F>(matrix: &CsrMatrix<F>, x: &[F]) -> SparseResult<Vec<F>>
where
    F: Float + NumAssign + SparseElement + Debug + 'static,
{
    let n = matrix.rows();
    let m = matrix.cols();
    if x.len() != m {
        return Err(SparseError::DimensionMismatch {
            expected: m,
            found: x.len(),
        });
    }

    let mut result = vec![F::sparse_zero(); n];
    for i in 0..n {
        let start = matrix.indptr[i];
        let end = matrix.indptr[i + 1];
        let mut sum = F::sparse_zero();
        for idx in start..end {
            sum += matrix.data[idx] * x[matrix.indices[idx]];
        }
        result[i] = sum;
    }
    Ok(result)
}

// ---------------------------------------------------------------------------
// Tests
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;

    /// Create a 5x5 symmetric positive definite diagonal matrix.
    fn create_diagonal_5x5() -> CsrMatrix<f64> {
        let rows = vec![0, 1, 2, 3, 4];
        let cols = vec![0, 1, 2, 3, 4];
        let data = vec![1.0, 2.0, 3.0, 4.0, 5.0];
        CsrMatrix::new(data, rows, cols, (5, 5)).expect("Failed to create diagonal")
    }

    /// Create a 6x6 symmetric tridiagonal matrix.
    fn create_tridiag_6x6() -> CsrMatrix<f64> {
        let mut rows = Vec::new();
        let mut cols = Vec::new();
        let mut data = Vec::new();
        for i in 0..6 {
            rows.push(i);
            cols.push(i);
            data.push(4.0);
            if i > 0 {
                rows.push(i);
                cols.push(i - 1);
                data.push(1.0);
            }
            if i < 5 {
                rows.push(i);
                cols.push(i + 1);
                data.push(1.0);
            }
        }
        CsrMatrix::new(data, rows, cols, (6, 6)).expect("Failed to create tridiag")
    }

    /// Create a 4x4 non-symmetric matrix.
    fn create_nonsymmetric_4x4() -> CsrMatrix<f64> {
        let rows = vec![0, 0, 1, 1, 2, 2, 3, 3];
        let cols = vec![0, 1, 0, 1, 2, 3, 2, 3];
        let data = vec![2.0, 1.0, 0.0, 3.0, 4.0, 1.0, 0.0, 5.0];
        CsrMatrix::new(data, rows, cols, (4, 4)).expect("Failed to create nonsymmetric")
    }

    #[test]
    fn test_method_selection_symmetric() {
        let mut config = SparseEigenConfig {
            n_eigenvalues: 3,
            target: EigenvalueTarget::LargestAlgebraic,
            symmetric: true,
            ..Default::default()
        };
        assert_eq!(select_method(&config, true), EigenMethod::Lobpcg);
        assert_eq!(
            select_method(&config, false),
            EigenMethod::ThickRestartLanczos
        );
        // LOBPCG looks at one end of the spectrum only.
        config.target = EigenvalueTarget::LargestMagnitude;
        assert_eq!(
            select_method(&config, true),
            EigenMethod::ThickRestartLanczos
        );
    }

    #[test]
    fn test_method_selection_nonsymmetric() {
        let config = SparseEigenConfig {
            n_eigenvalues: 3,
            target: EigenvalueTarget::LargestMagnitude,
            symmetric: false,
            ..Default::default()
        };
        let method = select_method(&config, false);
        assert_eq!(method, EigenMethod::Iram);
    }

    #[test]
    fn test_method_selection_forced() {
        let config = SparseEigenConfig {
            method: EigenMethod::Lobpcg,
            ..Default::default()
        };
        let method = select_method(&config, false);
        assert_eq!(method, EigenMethod::Lobpcg);
    }

    #[test]
    fn test_compute_residuals() {
        let mat = create_diagonal_5x5();
        // Eigenvector e_0 with eigenvalue 1.0
        let eigenvalues = Array1::from_vec(vec![1.0]);
        let mut eigenvectors = Array2::zeros((5, 1));
        eigenvectors[[0, 0]] = 1.0;

        let residuals =
            compute_residuals(&mat, &eigenvalues, &eigenvectors).expect("Residuals failed");
        assert_eq!(residuals.len(), 1);
        assert!(residuals[0] < 1e-14, "Residual too large: {}", residuals[0]);
    }

    #[test]
    fn test_compute_residuals_multiple() {
        let mat = create_diagonal_5x5();
        let eigenvalues = Array1::from_vec(vec![1.0, 5.0]);
        let mut eigenvectors = Array2::zeros((5, 2));
        eigenvectors[[0, 0]] = 1.0; // e_0
        eigenvectors[[4, 1]] = 1.0; // e_4

        let residuals =
            compute_residuals(&mat, &eigenvalues, &eigenvectors).expect("Residuals failed");
        assert_eq!(residuals.len(), 2);
        for (i, &r) in residuals.iter().enumerate() {
            assert!(r < 1e-14, "Residual {i} too large: {r}");
        }
    }

    #[test]
    fn test_check_eigenpairs_pass() {
        let mat = create_diagonal_5x5();
        let eigenvalues = Array1::from_vec(vec![3.0]);
        let mut eigenvectors = Array2::zeros((5, 1));
        eigenvectors[[2, 0]] = 1.0;

        let ok = check_eigenpairs(&mat, &eigenvalues, &eigenvectors, 1e-10).expect("Check failed");
        assert!(ok);
    }

    #[test]
    fn test_check_eigenpairs_fail() {
        let mat = create_diagonal_5x5();
        let eigenvalues = Array1::from_vec(vec![2.5]); // Wrong eigenvalue
        let mut eigenvectors = Array2::zeros((5, 1));
        eigenvectors[[2, 0]] = 1.0; // e_2 has eigenvalue 3.0, not 2.5

        let ok = check_eigenpairs(&mat, &eigenvalues, &eigenvectors, 1e-10).expect("Check failed");
        assert!(!ok);
    }

    #[test]
    fn test_build_shifted_matrix() {
        let mat = create_diagonal_5x5();
        let shifted = build_shifted_matrix(&mat, 2.0).expect("Shift failed");
        // Diagonal should be [1-2, 2-2, 3-2, 4-2, 5-2] = [-1, 0, 1, 2, 3]
        assert!((shifted.get(0, 0) - (-1.0)).abs() < 1e-14);
        assert!((shifted.get(1, 1) - 0.0).abs() < 1e-14);
        assert!((shifted.get(2, 2) - 1.0).abs() < 1e-14);
        assert!((shifted.get(3, 3) - 2.0).abs() < 1e-14);
        assert!((shifted.get(4, 4) - 3.0).abs() < 1e-14);
    }

    #[test]
    fn test_build_shifted_matrix_with_offdiag() {
        let mat = create_tridiag_6x6();
        let shifted = build_shifted_matrix(&mat, 1.0).expect("Shift failed");
        // Diagonal: 4 - 1 = 3
        assert!((shifted.get(0, 0) - 3.0).abs() < 1e-14);
        // Off-diagonal unchanged
        assert!((shifted.get(0, 1) - 1.0).abs() < 1e-14);
    }

    #[test]
    fn test_sparse_eig_non_square_error() {
        let rows = vec![0, 1];
        let cols = vec![0, 0];
        let data = vec![1.0, 2.0];
        let mat = CsrMatrix::new(data, rows, cols, (2, 3)).expect("Failed");
        let config = SparseEigenConfig::default();
        let result = sparse_eig(&mat, &config, None);
        assert!(result.is_err());
    }

    #[test]
    fn test_sparse_eig_zero_eigenvalues_error() {
        let mat = create_diagonal_5x5();
        let config = SparseEigenConfig {
            n_eigenvalues: 0,
            ..Default::default()
        };
        let result = sparse_eig(&mat, &config, None);
        assert!(result.is_err());
    }

    #[test]
    fn test_sparse_eig_too_many_eigenvalues_error() {
        let mat = create_diagonal_5x5();
        let config = SparseEigenConfig {
            n_eigenvalues: 10,
            ..Default::default()
        };
        let result = sparse_eig(&mat, &config, None);
        assert!(result.is_err());
    }

    #[test]
    fn test_cayley_transform() {
        let mat = create_diagonal_5x5();
        // For a diagonal matrix D with eigenvalue d_i:
        // Cayley eigenvalue = (d_i + sigma) / (d_i - sigma)
        let v = vec![1.0, 0.0, 0.0, 0.0, 0.0];
        let result = cayley_transform_matvec(&mat, 0.5, &v);
        match result {
            Ok(cv) => {
                // d_0 = 1.0, sigma = 0.5
                // Cayley eigenvalue = (1.0 + 0.5) / (1.0 - 0.5) = 3.0
                assert!(
                    (cv[0] - 3.0).abs() < 1e-10,
                    "Cayley[0] = {}, expected 3.0",
                    cv[0]
                );
                // All other components should be zero
                for i in 1..5 {
                    assert!(cv[i].abs() < 1e-10, "Cayley[{i}] = {}, expected 0", cv[i]);
                }
            }
            Err(e) => {
                panic!("Cayley transform failed: {e}");
            }
        }
    }

    #[test]
    fn test_config_defaults() {
        let config = SparseEigenConfig::default();
        assert_eq!(config.n_eigenvalues, 6);
        assert_eq!(config.method, EigenMethod::Auto);
        assert!(!config.symmetric);
        assert_eq!(config.max_iter, 300);
        assert!((config.tol - 1e-8).abs() < 1e-15);
    }

    #[test]
    fn test_eigenvalue_target_default() {
        let target = EigenvalueTarget::default();
        assert!(matches!(target, EigenvalueTarget::LargestMagnitude));
    }

    #[test]
    fn test_csr_matvec_internal() {
        let mat = create_diagonal_5x5();
        let x = vec![1.0, 2.0, 3.0, 4.0, 5.0];
        let y = csr_matvec(&mat, &x).expect("Matvec failed");
        assert_eq!(y, vec![1.0, 4.0, 9.0, 16.0, 25.0]);
    }

    #[test]
    fn test_csr_matvec_dimension_error() {
        let mat = create_diagonal_5x5();
        let x = vec![1.0, 2.0];
        let result = csr_matvec(&mat, &x);
        assert!(result.is_err());
    }

    fn assert_values(result: &SparseEigenResult<f64>, expected: &[f64]) {
        assert!(result.converged);
        assert_eq!(result.n_converged, expected.len());
        assert_eq!(result.eigenvalues.len(), expected.len());
        for (f, e) in result.eigenvalues.iter().zip(expected) {
            assert!(
                (f - e).abs() < 1e-7,
                "{} instead of {expected:?}",
                result.eigenvalues
            );
        }
        assert!(result.residual_norms.iter().all(|&r| r < 1e-5));
    }

    #[test]
    fn test_sparse_eigsh_every_target() {
        let largest = EigenvalueTarget::LargestAlgebraic;
        let result = sparse_eigsh(&create_diagonal_5x5(), 2, largest.clone(), None, None);
        assert_values(&result.expect("diagonal"), &[5.0, 4.0]);
        // 4 + 2 cos(kπ/7)
        let value = |k: f64| 4.0 + 2.0 * (k * std::f64::consts::PI / 7.0).cos();
        let result = sparse_eigsh(&create_tridiag_6x6(), 2, largest, None, None);
        assert_values(&result.expect("tridiagonal"), &[value(1.0), value(2.0)]);

        // 1 + 1.5 cos(kπ/(n+1)) * 2: both signs
        for n in [20, 300] {
            let (mut rows, mut cols, mut data) = (vec![], vec![], vec![]);
            for i in 0..n {
                rows.push(i);
                cols.push(i);
                data.push(1.0);
                if i > 0 {
                    rows.extend([i, i - 1]);
                    cols.extend([i - 1, i]);
                    data.extend([1.5, 1.5]);
                }
            }
            let matrix = CsrMatrix::new(data, rows, cols, (n, n)).expect("matrix");
            let mut exact: Vec<f64> = (1..=n)
                .map(|k| 1.0 + 3.0 * (k as f64 * std::f64::consts::PI / (n + 1) as f64).cos())
                .collect();
            for target in [
                EigenvalueTarget::LargestAlgebraic,
                EigenvalueTarget::SmallestAlgebraic,
                EigenvalueTarget::LargestMagnitude,
                EigenvalueTarget::SmallestMagnitude,
                EigenvalueTarget::NearestTo(1.3),
            ] {
                let key = |x: f64| match &target {
                    EigenvalueTarget::LargestAlgebraic => -x,
                    EigenvalueTarget::SmallestAlgebraic => x,
                    EigenvalueTarget::LargestMagnitude => -x.abs(),
                    EigenvalueTarget::SmallestMagnitude => x.abs(),
                    EigenvalueTarget::NearestTo(s) => (x - s).abs(),
                };
                exact.sort_by(|&a, &b| key(a).total_cmp(&key(b)));
                let result = sparse_eigsh(&matrix, 3, target.clone(), None, None);
                assert_values(&result.expect("symmetric"), &exact[..3]);
                let result = sparse_eigs(&matrix, 3, target.clone(), None);
                assert_values(&result.expect("general"), &exact[..3]);
            }
        }
    }

    #[test]
    fn test_lobpcg_of_the_largest_modulus() {
        let n = 12;
        let diagonal: Vec<f64> = (0..n).map(|i| i as f64 - 7.5).collect();
        let places: Vec<usize> = (0..n).collect();
        let matrix = CsrMatrix::new(diagonal, places.clone(), places, (n, n)).expect("matrix");
        let config = |target| SparseEigenConfig {
            n_eigenvalues: 3,
            target,
            method: EigenMethod::Lobpcg,
            symmetric: true,
            ..Default::default()
        };
        let result = sparse_eig(&matrix, &config(EigenvalueTarget::LargestMagnitude), None);
        assert_values(&result.expect("LOBPCG"), &[-7.5, -6.5, -5.5]);
        let result = sparse_eig(&matrix, &config(EigenvalueTarget::SmallestMagnitude), None);
        assert!(result.is_err());
    }

    #[test]
    fn test_sparse_eigs_nonsymmetric() {
        let mat = create_nonsymmetric_4x4();
        let result = sparse_eigs(&mat, 2, EigenvalueTarget::LargestMagnitude, Some(1e-10));
        assert_values(&result.expect("triangular"), &[5.0, 4.0]);
    }
}
