//! Advanced Krylov subspace eigensolvers
//!
//! This module provides production-quality implementations of:
//!
//! - **Implicitly Restarted Arnoldi Method (IRAM)** for general (non-symmetric) matrices,
//!   in the equivalent form of Krylov-Schur restarts
//! - **Thick-Restart Lanczos** for symmetric matrices
//! - **Shift-and-Invert mode** for computing interior eigenvalues
//!
//! # References
//!
//! - Sorensen, D.C. (1992). "Implicit application of polynomial filters in a k-step
//!   Arnoldi method". SIAM J. Matrix Anal. Appl. 13(1), 357-385.
//! - Wu, K. & Simon, H. (2000). "Thick-restart Lanczos method for large symmetric
//!   eigenvalue problems". SIAM J. Matrix Anal. Appl. 22(2), 602-616.

pub mod augmented;
pub mod deflation;
pub mod gmres_dr;
pub mod recycled_krylov;

pub use augmented::AugmentedKrylov;
pub use deflation::HarmonicRitzDeflation;
pub use gmres_dr::GmresDR;
pub use recycled_krylov::RecycledGmres;

use crate::csr::CsrMatrix;
use crate::error::{SparseError, SparseResult};
use crate::iterative_solvers::Preconditioner;
use crate::linalg::eigen::general::{
    general_pairs, general_shift_invert_pairs, ComplexEigenResult,
};
use crate::linalg::eigen::restarted::{Request, Target};
use crate::linalg::eigen::symmetric::{multiply, shift_invert_pairs, symmetric_pairs, Transform};
use crate::linalg::eigen::EigenResult;
use scirs2_core::ndarray::{Array1, Array2};
use scirs2_core::numeric::{Float, NumAssign, SparseElement};
use std::fmt::Debug;
use std::iter::Sum;

// ---------------------------------------------------------------------------
// Configuration types
// ---------------------------------------------------------------------------

/// Specifies which eigenvalues to target.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum WhichEigenvalues {
    /// Largest magnitude eigenvalues.
    #[default]
    LargestMagnitude,
    /// Smallest magnitude eigenvalues.
    SmallestMagnitude,
    /// Largest real part.
    LargestReal,
    /// Smallest real part.
    SmallestReal,
    /// Eigenvalues closest to a given shift (requires shift-and-invert).
    NearShift,
}

/// Configuration for the Implicitly Restarted Arnoldi Method.
#[derive(Debug, Clone)]
pub struct IramConfig {
    /// Number of eigenvalues to compute.
    pub n_eigenvalues: usize,
    /// Dimension of the Krylov subspace (must be > n_eigenvalues).
    pub krylov_dim: usize,
    /// Maximum number of restart cycles.
    pub max_restarts: usize,
    /// Convergence tolerance.
    pub tol: f64,
    /// Which eigenvalues to target.
    pub which: WhichEigenvalues,
    /// Has no effect any more: interior eigenvalues (`SmallestMagnitude` or a
    /// shift) come from a factorised matrix, where Ritz values are good.
    pub harmonic_ritz: bool,
    /// Shift value for shift-and-invert mode.
    pub shift: Option<f64>,
    /// Whether to print convergence diagnostics.
    pub verbose: bool,
}

impl Default for IramConfig {
    fn default() -> Self {
        Self {
            n_eigenvalues: 6,
            krylov_dim: 20,
            max_restarts: 300,
            tol: 1e-10,
            which: WhichEigenvalues::LargestMagnitude,
            harmonic_ritz: false,
            shift: None,
            verbose: false,
        }
    }
}

/// Configuration for the Thick-Restart Lanczos method.
#[derive(Debug, Clone)]
pub struct ThickRestartLanczosConfig {
    /// Number of eigenvalues to compute.
    pub n_eigenvalues: usize,
    /// Maximum Lanczos basis size before restart.
    pub max_basis_size: usize,
    /// Maximum number of restart cycles.
    pub max_restarts: usize,
    /// Convergence tolerance.
    pub tol: f64,
    /// Which eigenvalues to compute: "smallest" or "largest".
    pub which: WhichEigenvalues,
    /// Shift value for shift-and-invert mode (None = standard mode).
    pub shift: Option<f64>,
    /// Whether to print convergence diagnostics.
    pub verbose: bool,
}

impl Default for ThickRestartLanczosConfig {
    fn default() -> Self {
        Self {
            n_eigenvalues: 6,
            max_basis_size: 30,
            max_restarts: 300,
            tol: 1e-10,
            which: WhichEigenvalues::SmallestReal,
            shift: None,
            verbose: false,
        }
    }
}

/// Result of a Krylov eigensolver computation.
#[derive(Debug, Clone)]
pub struct KrylovEigenResult<F> {
    /// Converged eigenvalues.
    pub eigenvalues: Array1<F>,
    /// Converged eigenvectors (stored column-wise).
    pub eigenvectors: Array2<F>,
    /// Number of restart cycles performed.
    pub restarts: usize,
    /// Total number of matrix-vector products.
    pub matvec_count: usize,
    /// Residual norms for each eigenpair.
    pub residual_norms: Vec<F>,
    /// Whether all requested eigenvalues converged.
    pub converged: bool,
    /// Number of converged eigenpairs.
    pub n_converged: usize,
}

// ---------------------------------------------------------------------------
// Shift-and-invert operator
// ---------------------------------------------------------------------------

// ---------------------------------------------------------------------------
// Implicitly Restarted Arnoldi Method (IRAM)
// ---------------------------------------------------------------------------

/// Run the Implicitly Restarted Arnoldi Method for computing eigenvalues of
/// a general (non-symmetric) sparse matrix.
///
/// # Arguments
///
/// * `a` - Sparse matrix in CSR format
/// * `config` - Solver configuration
/// * `initial_vector` - Optional starting vector
///
/// # Returns
///
/// A `KrylovEigenResult` containing eigenvalues, eigenvectors, and convergence info;
/// an error if one of the eigenvalues is complex (see
/// [`eigs_complex`](crate::linalg::eigs_complex)).
pub fn iram<F>(
    a: &CsrMatrix<F>,
    config: &IramConfig,
    initial_vector: Option<&Array1<F>>,
) -> SparseResult<KrylovEigenResult<F>>
where
    F: Float + NumAssign + Sum + SparseElement + Debug + 'static,
{
    let n = square_order(a, "IRAM")?;
    let k = config.n_eigenvalues;
    if k == 0 {
        return Err(SparseError::ValueError(
            "n_eigenvalues must be > 0".to_string(),
        ));
    }
    if config.krylov_dim <= k {
        return Err(SparseError::ValueError(format!(
            "krylov_dim ({}) must be > n_eigenvalues ({k})",
            config.krylov_dim
        )));
    }
    let request = Request {
        count: k.min(n),
        target: target_of(config.which),
        subspace: config.krylov_dim,
        grow: false,
        max_restarts: config.max_restarts,
        tolerance: F::from(config.tol).unwrap_or_else(F::epsilon),
    };
    let start = start_vector(initial_vector)?;
    let elements = elements_of(a);
    let pairs = match shift_of(config.shift, config.which)? {
        Some(sigma) => general_shift_invert_pairs(&elements, n, sigma, start.as_deref(), &request)?,
        None => general_pairs(&elements, n, start.as_deref(), &request)?,
    };
    let (restarts, n_converged) = (pairs.restarts, pairs.accepted);
    let result = ComplexEigenResult::from_pairs(&elements, pairs, true)?.into_real()?;
    Ok(report(result, restarts, n_converged))
}

// ---------------------------------------------------------------------------
// Thick-Restart Lanczos
// ---------------------------------------------------------------------------

/// Run the Thick-Restart Lanczos method for computing eigenvalues of a
/// symmetric sparse matrix.
///
/// This method is specifically designed for symmetric matrices and exploits
/// the three-term recurrence to reduce memory and computation.
///
/// # Arguments
///
/// * `a` - Symmetric sparse matrix in CSR format
/// * `config` - Solver configuration
/// * `initial_vector` - Optional starting vector
pub fn thick_restart_lanczos<F>(
    a: &CsrMatrix<F>,
    config: &ThickRestartLanczosConfig,
    initial_vector: Option<&Array1<F>>,
) -> SparseResult<KrylovEigenResult<F>>
where
    F: Float + NumAssign + Sum + SparseElement + Debug + 'static,
{
    let n = square_order(a, "Thick-restart Lanczos")?;
    let k = config.n_eigenvalues;
    if k == 0 {
        return Err(SparseError::ValueError(
            "n_eigenvalues must be > 0".to_string(),
        ));
    }
    if config.max_basis_size <= k {
        return Err(SparseError::ValueError(format!(
            "max_basis_size ({}) must be > n_eigenvalues ({k})",
            config.max_basis_size
        )));
    }
    let mut request = Request {
        count: k.min(n),
        target: target_of(config.which),
        subspace: config.max_basis_size,
        grow: false,
        max_restarts: config.max_restarts,
        tolerance: F::from(config.tol).unwrap_or_else(F::epsilon),
    };
    let start = start_vector(initial_vector)?;
    let elements = elements_of(a);
    let pairs = match shift_of(config.shift, config.which)? {
        Some(sigma) => {
            request.target = Target::LargestMagnitude;
            let transform = Transform::ShiftInvert(sigma);
            shift_invert_pairs(&elements, None, n, transform, start.as_deref(), &request)?
        }
        None => symmetric_pairs(&elements, None, n, start.as_deref(), &request)?,
    };
    let (restarts, n_converged) = (pairs.restarts, pairs.accepted);
    let product = |x: &[F]| Ok(multiply(&elements, x));
    let result = EigenResult::from_pairs(pairs, &product, None, true)?;
    Ok(report(result, restarts, n_converged))
}

fn square_order<F>(a: &CsrMatrix<F>, method: &str) -> SparseResult<usize>
where
    F: Float + SparseElement + Debug + 'static,
{
    let (rows, cols) = a.shape();
    if rows != cols {
        return Err(SparseError::ValueError(format!(
            "{method} requires a square matrix"
        )));
    }
    Ok(rows)
}

fn elements_of<F>(a: &CsrMatrix<F>) -> Vec<(usize, usize, F)>
where
    F: Float + SparseElement + Debug + 'static,
{
    let (rows, cols, data) = a.get_triplets();
    rows.into_iter()
        .zip(cols)
        .zip(data)
        .map(|((i, j), v)| (i, j, v))
        .collect()
}

fn target_of(which: WhichEigenvalues) -> Target {
    match which {
        WhichEigenvalues::LargestMagnitude | WhichEigenvalues::NearShift => {
            Target::LargestMagnitude
        }
        WhichEigenvalues::SmallestMagnitude => Target::SmallestMagnitude,
        WhichEigenvalues::LargestReal => Target::LargestReal,
        WhichEigenvalues::SmallestReal => Target::SmallestReal,
    }
}

fn shift_of<F: Float>(shift: Option<f64>, which: WhichEigenvalues) -> SparseResult<Option<F>> {
    if shift.is_none() && which == WhichEigenvalues::NearShift {
        return Err(SparseError::ValueError(
            "NearShift needs a shift".to_string(),
        ));
    }
    Ok(shift.and_then(F::from))
}

fn start_vector<F: Float>(vector: Option<&Array1<F>>) -> SparseResult<Option<Vec<F>>> {
    match vector {
        Some(v) if v.iter().all(|x| *x == F::zero()) => Err(SparseError::ValueError(
            "The initial vector must not be zero".to_string(),
        )),
        other => Ok(other.map(|v| v.to_vec())),
    }
}

fn report<F: Float + Debug>(
    result: EigenResult<F>,
    restarts: usize,
    n_converged: usize,
) -> KrylovEigenResult<F> {
    KrylovEigenResult {
        eigenvalues: result.eigenvalues,
        eigenvectors: result
            .eigenvectors
            .unwrap_or_else(|| Array2::from_elem((0, 0), F::zero())),
        restarts,
        matvec_count: result.iterations,
        residual_norms: result.residuals.to_vec(),
        converged: result.converged,
        n_converged,
    }
}

// ---------------------------------------------------------------------------
// Tests
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;

    fn build_tridiag_spd(n: usize) -> CsrMatrix<f64> {
        let mut rows = Vec::new();
        let mut cols = Vec::new();
        let mut data = Vec::new();
        for i in 0..n {
            if i > 0 {
                rows.push(i);
                cols.push(i - 1);
                data.push(-1.0);
            }
            rows.push(i);
            cols.push(i);
            data.push(2.0);
            if i + 1 < n {
                rows.push(i);
                cols.push(i + 1);
                data.push(-1.0);
            }
        }
        CsrMatrix::new(data, rows, cols, (n, n)).expect("valid matrix")
    }

    fn build_diag_matrix(diag: &[f64]) -> CsrMatrix<f64> {
        let n = diag.len();
        let rows: Vec<usize> = (0..n).collect();
        let cols: Vec<usize> = (0..n).collect();
        CsrMatrix::new(diag.to_vec(), rows, cols, (n, n)).expect("valid matrix")
    }

    #[test]
    fn test_iram_largest_eigenvalue_diagonal() {
        let diag = vec![1.0, 3.0, 5.0, 7.0, 9.0, 11.0, 13.0, 15.0];
        let a = build_diag_matrix(&diag);
        let config = IramConfig {
            n_eigenvalues: 2,
            krylov_dim: 6,
            max_restarts: 100,
            tol: 1e-6,
            which: WhichEigenvalues::LargestMagnitude,
            ..Default::default()
        };
        let result = iram(&a, &config, None).expect("iram should succeed");
        // The largest eigenvalue should be 15.0
        let mut eigs: Vec<f64> = result.eigenvalues.to_vec();
        eigs.sort_by(|a, b| b.partial_cmp(a).unwrap_or(std::cmp::Ordering::Equal));
        assert!(
            (eigs[0] - 15.0).abs() < 1e-9,
            "Expected ~15.0, got {}",
            eigs[0]
        );
    }

    #[test]
    fn test_iram_tridiag() {
        let n = 20;
        let a = build_tridiag_spd(n);
        let config = IramConfig {
            n_eigenvalues: 2,
            krylov_dim: 10,
            max_restarts: 200,
            tol: 1e-6,
            which: WhichEigenvalues::LargestMagnitude,
            ..Default::default()
        };
        let result = iram(&a, &config, None).expect("iram should succeed");
        // The largest eigenvalue of 1D Laplacian: ~ 4*sin^2(n*pi/(2*(n+1)))
        let lambda_max = 4.0
            * (std::f64::consts::PI * n as f64 / (2.0 * (n as f64 + 1.0)))
                .sin()
                .powi(2);
        let eigs = result.eigenvalues.to_vec();
        let max_computed = eigs.iter().copied().fold(f64::NEG_INFINITY, f64::max);
        assert!(
            (max_computed - lambda_max).abs() < 1e-9,
            "Expected ~{lambda_max}, got {max_computed}"
        );
    }

    #[test]
    fn test_iram_with_initial_vector() {
        let n = 10;
        let a = build_diag_matrix(&[1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0, 10.0]);
        let v0 = Array1::ones(n);
        let config = IramConfig {
            n_eigenvalues: 1,
            krylov_dim: 5,
            max_restarts: 100,
            tol: 1e-6,
            which: WhichEigenvalues::LargestMagnitude,
            ..Default::default()
        };
        let result = iram(&a, &config, Some(&v0)).expect("iram with initial vector");
        assert!(
            (result.eigenvalues[0] - 10.0).abs() < 1e-9,
            "Expected ~10.0, got {}",
            result.eigenvalues[0]
        );
    }

    #[test]
    fn test_iram_smallest_eigenvalue() {
        let diag: Vec<f64> = (1..=10).map(|i| i as f64).collect();
        let a = build_diag_matrix(&diag);
        let config = IramConfig {
            n_eigenvalues: 1,
            krylov_dim: 6,
            max_restarts: 200,
            tol: 1e-6,
            which: WhichEigenvalues::SmallestMagnitude,
            ..Default::default()
        };
        let result = iram(&a, &config, None).expect("iram smallest");
        assert!(
            (result.eigenvalues[0] - 1.0).abs() < 1e-9,
            "Expected 1.0, got {}",
            result.eigenvalues[0]
        );
    }

    #[test]
    fn test_iram_error_non_square() {
        let a = CsrMatrix::new(vec![1.0, 2.0], vec![0, 1], vec![0, 1], (2, 3))
            .expect("valid rect matrix");
        let config = IramConfig::default();
        assert!(iram(&a, &config, None).is_err());
    }

    #[test]
    fn test_iram_error_krylov_too_small() {
        let a = build_diag_matrix(&[1.0, 2.0, 3.0]);
        let config = IramConfig {
            n_eigenvalues: 3,
            krylov_dim: 3,
            ..Default::default()
        };
        assert!(iram(&a, &config, None).is_err());
    }

    #[test]
    fn test_thick_restart_lanczos_smallest() {
        let n = 20;
        let a = build_tridiag_spd(n);
        let config = ThickRestartLanczosConfig {
            n_eigenvalues: 2,
            max_basis_size: 10,
            max_restarts: 200,
            tol: 1e-6,
            which: WhichEigenvalues::SmallestReal,
            ..Default::default()
        };
        let result = thick_restart_lanczos(&a, &config, None).expect("thick-restart lanczos");
        let lambda_min = 4.0
            * (std::f64::consts::PI / (2.0 * (n as f64 + 1.0)))
                .sin()
                .powi(2);
        let min_computed = result
            .eigenvalues
            .iter()
            .copied()
            .fold(f64::INFINITY, f64::min);
        assert!(
            (min_computed - lambda_min).abs() < 1e-9,
            "Expected ~{lambda_min}, got {min_computed}"
        );
    }

    #[test]
    fn test_thick_restart_lanczos_largest() {
        let n = 20;
        let a = build_tridiag_spd(n);
        let config = ThickRestartLanczosConfig {
            n_eigenvalues: 1,
            max_basis_size: 10,
            max_restarts: 200,
            tol: 1e-6,
            which: WhichEigenvalues::LargestReal,
            ..Default::default()
        };
        let result = thick_restart_lanczos(&a, &config, None).expect("thick-restart lanczos");
        let lambda_max = 4.0
            * (std::f64::consts::PI * n as f64 / (2.0 * (n as f64 + 1.0)))
                .sin()
                .powi(2);
        let max_computed = result.eigenvalues[0];
        assert!(
            (max_computed - lambda_max).abs() < 1e-9,
            "Expected ~{lambda_max}, got {max_computed}"
        );
    }

    #[test]
    fn test_thick_restart_lanczos_diagonal() {
        let diag: Vec<f64> = (1..=10).map(|i| i as f64).collect();
        let a = build_diag_matrix(&diag);
        let config = ThickRestartLanczosConfig {
            n_eigenvalues: 2,
            max_basis_size: 8,
            max_restarts: 300,
            tol: 1e-4,
            which: WhichEigenvalues::SmallestReal,
            ..Default::default()
        };
        let result = thick_restart_lanczos(&a, &config, None).expect("lanczos diagonal");
        // Check that the result contains eigenvalues in the expected range
        let mut eigs: Vec<f64> = result.eigenvalues.to_vec();
        eigs.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
        assert!((eigs[0] - 1.0).abs() < 1e-7 && (eigs[1] - 2.0).abs() < 1e-7);
    }

    #[test]
    fn test_thick_restart_lanczos_error_non_square() {
        let a = CsrMatrix::new(vec![1.0, 2.0], vec![0, 1], vec![0, 1], (2, 3))
            .expect("valid rect matrix");
        let config = ThickRestartLanczosConfig::default();
        assert!(thick_restart_lanczos(&a, &config, None).is_err());
    }

    #[test]
    fn test_iram_harmonic_ritz() {
        let diag: Vec<f64> = (1..=8).map(|i| i as f64).collect();
        let a = build_diag_matrix(&diag);
        let config = IramConfig {
            n_eigenvalues: 1,
            krylov_dim: 5,
            max_restarts: 100,
            tol: 1e-4,
            which: WhichEigenvalues::LargestMagnitude,
            harmonic_ritz: true,
            shift: Some(0.0),
            ..Default::default()
        };
        let result = iram(&a, &config, None).expect("iram harmonic");
        // The one that is closest to the shift
        assert!((result.eigenvalues[0] - 1.0).abs() < 1e-7);
    }
}
