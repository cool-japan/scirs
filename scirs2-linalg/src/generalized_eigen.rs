//! Generalized eigenvalue problems: Av = λBv.
//!
//! Algorithms:
//! - Cholesky-based reduction when B is symmetric positive definite (SPD)
//! - B⁻¹A approach for general square problems using Hessenberg QR iteration
//! - Simultaneous diagonalization of two symmetric matrices
//!
//! # References
//! - Golub & Van Loan, *Matrix Computations*, 4th ed., Chapters 7–8
//! - Anderson et al., *LAPACK Users' Guide*, 3rd ed.

use crate::error::{LinalgError, LinalgResult};
use scirs2_core::ndarray::{Array1, Array2, ArrayView2, ScalarOperand};
use scirs2_core::numeric::{Float, NumAssign};
use std::fmt::{Debug, Display};
use std::iter::Sum;

// ---------------------------------------------------------------------------
// Trait alias
// ---------------------------------------------------------------------------

/// Trait alias for floating-point scalars used throughout this module.
pub trait GenEigFloat:
    Float + NumAssign + Sum + ScalarOperand + Debug + Display + Send + Sync + 'static
{
}
impl<F> GenEigFloat for F where
    F: Float + NumAssign + Sum + ScalarOperand + Debug + Display + Send + Sync + 'static
{
}

// ---------------------------------------------------------------------------
// Result types
// ---------------------------------------------------------------------------

/// Result of a generalized eigenvalue decomposition for `Av = λBv`.
#[derive(Debug, Clone)]
pub struct GeneralizedEigenResult<F: GenEigFloat> {
    /// Real parts of generalized eigenvalues λ.
    pub eigenvalues_re: Array1<F>,
    /// Imaginary parts of generalized eigenvalues λ (zero for symmetric problems).
    pub eigenvalues_im: Array1<F>,
    /// Right eigenvectors (columns), shape `[n, n]`.  Present when requested.
    ///
    /// Of a pair of complex eigenvalues, the first column holds the real part and the second one the
    /// imaginary part of the eigenvector of the first of them.
    pub right_eigenvectors: Option<Array2<F>>,
    /// Left eigenvectors (columns), shape `[n, n]`.  Present when requested.
    pub left_eigenvectors: Option<Array2<F>>,
    /// Whether the solver converged within the iteration budget.
    pub converged: bool,
}

// ---------------------------------------------------------------------------
// Builder / configuration struct
// ---------------------------------------------------------------------------

/// Solver configuration for the generalized eigenvalue problem `Av = λBv`.
///
/// # Examples
///
/// ```
/// use scirs2_core::ndarray::array;
/// use scirs2_linalg::generalized_eigen::GeneralizedEigen;
///
/// let a = array![[2.0_f64, 1.0], [1.0, 2.0]];
/// let b = array![[3.0_f64, 1.0], [1.0, 3.0]];
/// let result = GeneralizedEigen::new()
///     .spd()
///     .solve(&a.view(), &b.view())
///     .expect("solve failed");
/// assert_eq!(result.eigenvalues_re.len(), 2);
/// ```
#[derive(Debug, Clone)]
pub struct GeneralizedEigen {
    /// Whether to compute eigenvectors.
    pub compute_eigenvectors: bool,
    /// Treat B as symmetric positive definite (enables Cholesky-based reduction).
    pub assume_b_spd: bool,
    /// Not used: the solvers iterate until they converge, or return an error.
    pub max_iter: usize,
    /// Not used: the eigenvalues are computed to working precision.
    pub tol: f64,
}

impl Default for GeneralizedEigen {
    fn default() -> Self {
        Self {
            compute_eigenvectors: true,
            assume_b_spd: false,
            max_iter: 1000,
            tol: 1e-12,
        }
    }
}

impl GeneralizedEigen {
    /// Create a new solver with default parameters.
    pub fn new() -> Self {
        Self::default()
    }

    /// Mark B as symmetric positive definite.  Enables Cholesky-based reduction.
    pub fn spd(mut self) -> Self {
        self.assume_b_spd = true;
        self
    }

    /// Set whether to compute eigenvectors.
    pub fn compute_eigenvectors(mut self, flag: bool) -> Self {
        self.compute_eigenvectors = flag;
        self
    }

    /// Set maximum QR iterations.
    pub fn max_iter(mut self, max_iter: usize) -> Self {
        self.max_iter = max_iter;
        self
    }

    /// Set convergence tolerance.
    pub fn tol(mut self, tol: f64) -> Self {
        self.tol = tol;
        self
    }

    /// Solve the generalized eigenvalue problem `Av = λBv`.
    ///
    /// # Arguments
    /// * `a` - Square matrix A (n×n)
    /// * `b` - Square matrix B (n×n)
    ///
    /// # Errors
    /// Returns `LinalgError` for empty, non-square, or incompatible matrices, and
    /// for a singular or non-positive-definite B when SPD mode is active.
    pub fn solve<F: GenEigFloat>(
        &self,
        a: &ArrayView2<F>,
        b: &ArrayView2<F>,
    ) -> LinalgResult<GeneralizedEigenResult<F>> {
        let n = a.nrows();
        if n == 0 {
            return Err(LinalgError::DimensionError(
                "GeneralizedEigen: matrix is empty".into(),
            ));
        }
        if a.ncols() != n {
            return Err(LinalgError::ShapeError(
                "GeneralizedEigen: A must be square".into(),
            ));
        }
        if b.nrows() != n || b.ncols() != n {
            return Err(LinalgError::ShapeError(
                "GeneralizedEigen: B must be the same size as A".into(),
            ));
        }

        if self.assume_b_spd {
            self.solve_spd(a, b, n)
        } else {
            self.solve_general(a, b, n)
        }
    }

    // -----------------------------------------------------------------------
    // SPD path: Cholesky reduction  Av = λBv  →  (L⁻¹ A L⁻ᵀ) w = λ w
    // -----------------------------------------------------------------------
    fn solve_spd<F: GenEigFloat>(
        &self,
        a: &ArrayView2<F>,
        b: &ArrayView2<F>,
        n: usize,
    ) -> LinalgResult<GeneralizedEigenResult<F>> {
        // Cholesky: B = L Lᵀ
        let l = cholesky_lower(b, n)?;
        // L⁻¹
        let l_inv = lower_tri_inv(&l, n)?;
        // C = L⁻¹ A L⁻ᵀ  (symmetric)
        let l_inv_t = l_inv.t().to_owned();
        let inner = matmul_nn(&l_inv.view(), a, n, n, n);
        let c = matmul_nn(&inner.view(), &l_inv_t.view(), n, n, n);

        let (eigenvalues_re, raw_vecs) = crate::nested::eigh_by_magnitude(&c.view())?;
        let eigenvalues_im = Array1::<F>::zeros(n);

        // Transform eigenvectors back: v = L⁻ᵀ w
        let eigenvectors = if self.compute_eigenvectors {
            // raw_vecs columns are the eigenvectors w; v = L⁻ᵀ w
            let l_inv_t_mat = l_inv.t().to_owned();
            Some(matmul_nn(&l_inv_t_mat.view(), &raw_vecs.view(), n, n, n))
        } else {
            None
        };

        Ok(GeneralizedEigenResult {
            eigenvalues_re,
            eigenvalues_im,
            right_eigenvectors: eigenvectors.clone(),
            left_eigenvectors: eigenvectors,
            converged: true,
        })
    }

    // -----------------------------------------------------------------------
    // General path: B⁻¹A  →  standard (non-symmetric) eigenvalue problem
    // -----------------------------------------------------------------------
    fn solve_general<F: GenEigFloat>(
        &self,
        a: &ArrayView2<F>,
        b: &ArrayView2<F>,
        n: usize,
    ) -> LinalgResult<GeneralizedEigenResult<F>> {
        let (values, vectors) = crate::eigen::generalized::eig_gen(a, b, None)?;
        let eigenvalues_re = values.mapv(|x| x.re);
        let eigenvalues_im = values.mapv(|x| x.im);
        let right_vecs = crate::eigen::pair::real_columns(&values, &vectors);

        Ok(GeneralizedEigenResult {
            eigenvalues_re,
            eigenvalues_im,
            right_eigenvectors: if self.compute_eigenvectors {
                Some(right_vecs)
            } else {
                None
            },
            left_eigenvectors: None,
            converged: true,
        })
    }
}

// ---------------------------------------------------------------------------
// Cholesky decomposition (lower triangular, in-place)
// ---------------------------------------------------------------------------

/// Compute the lower Cholesky factor L such that A = LLᵀ.
///
/// # Errors
/// Returns `LinalgError::NonPositiveDefiniteError` if A is not SPD.
pub fn cholesky_lower<F: GenEigFloat>(a: &ArrayView2<F>, n: usize) -> LinalgResult<Array2<F>> {
    let mut l = Array2::<F>::zeros((n, n));
    for i in 0..n {
        for j in 0..=i {
            let mut s = a[[i, j]];
            for k in 0..j {
                s -= l[[i, k]] * l[[j, k]];
            }
            if i == j {
                if s <= F::zero() {
                    return Err(LinalgError::NonPositiveDefiniteError(format!(
                        "Matrix is not positive definite at pivot ({i}, {i})"
                    )));
                }
                l[[i, j]] = s.sqrt();
            } else {
                let diag = l[[j, j]];
                if diag.abs() < F::epsilon() * F::from(100.0).unwrap_or(F::one()) {
                    return Err(LinalgError::SingularMatrixError(format!(
                        "Near-zero diagonal in Cholesky at ({j}, {j})"
                    )));
                }
                l[[i, j]] = s / diag;
            }
        }
    }
    Ok(l)
}

/// Invert a lower-triangular matrix by back-substitution.
fn lower_tri_inv<F: GenEigFloat>(l: &Array2<F>, n: usize) -> LinalgResult<Array2<F>> {
    let mut inv = Array2::<F>::zeros((n, n));
    let eps = F::epsilon() * F::from(100.0).unwrap_or(F::one());

    for col in 0..n {
        if l[[col, col]].abs() < eps {
            return Err(LinalgError::SingularMatrixError(format!(
                "Near-zero diagonal at ({col}, {col}) in lower_tri_inv"
            )));
        }
        inv[[col, col]] = F::one() / l[[col, col]];
        for row in (col + 1)..n {
            let mut s = F::zero();
            for k in col..row {
                s += l[[row, k]] * inv[[k, col]];
            }
            if l[[row, row]].abs() < eps {
                return Err(LinalgError::SingularMatrixError(format!(
                    "Near-zero diagonal at ({row}, {row}) in lower_tri_inv"
                )));
            }
            inv[[row, col]] = -s / l[[row, row]];
        }
    }
    Ok(inv)
}

// ---------------------------------------------------------------------------
// Dense matrix multiply: C (m×p) = A (m×k) · B (k×p)
// ---------------------------------------------------------------------------
fn matmul_nn<F: GenEigFloat>(
    a: &ArrayView2<F>,
    b: &ArrayView2<F>,
    m: usize,
    k: usize,
    p: usize,
) -> Array2<F> {
    let mut c = Array2::<F>::zeros((m, p));
    for i in 0..m {
        for l in 0..k {
            let a_il = a[[i, l]];
            if a_il == F::zero() {
                continue;
            }
            for j in 0..p {
                c[[i, j]] += a_il * b[[l, j]];
            }
        }
    }
    c
}

// ---------------------------------------------------------------------------
// Gauss-Jordan matrix inverse
// ---------------------------------------------------------------------------
fn mat_inv_gauss<F: GenEigFloat>(a: &ArrayView2<F>, n: usize) -> LinalgResult<Array2<F>> {
    // Augmented matrix [A | I]
    let mut aug: Vec<Vec<F>> = (0..n)
        .map(|i| {
            let mut row: Vec<F> = (0..n).map(|j| a[[i, j]]).collect();
            for j in 0..n {
                row.push(if i == j { F::one() } else { F::zero() });
            }
            row
        })
        .collect();

    let eps = F::epsilon() * F::from(100.0).unwrap_or(F::one());

    for col in 0..n {
        // Partial pivot
        let pivot_row = (col..n)
            .max_by(|&r1, &r2| {
                aug[r1][col]
                    .abs()
                    .partial_cmp(&aug[r2][col].abs())
                    .unwrap_or(std::cmp::Ordering::Equal)
            })
            .unwrap_or(col);
        aug.swap(col, pivot_row);

        let pivot = aug[col][col];
        if pivot.abs() < eps {
            return Err(LinalgError::SingularMatrixError(
                "Matrix is singular (near-zero pivot in Gauss-Jordan)".into(),
            ));
        }
        let inv_pivot = F::one() / pivot;
        for j in 0..2 * n {
            aug[col][j] *= inv_pivot;
        }
        for i in 0..n {
            if i != col {
                let factor = aug[i][col];
                if factor == F::zero() {
                    continue;
                }
                for j in 0..2 * n {
                    let v = aug[col][j];
                    aug[i][j] -= factor * v;
                }
            }
        }
    }

    let mut inv = Array2::<F>::zeros((n, n));
    for i in 0..n {
        for j in 0..n {
            inv[[i, j]] = aug[i][n + j];
        }
    }
    Ok(inv)
}

// ---------------------------------------------------------------------------
// Public standalone utilities
// ---------------------------------------------------------------------------

/// Compute the Cholesky factor L such that A = LLᵀ.
///
/// # Arguments
/// * `a` - Symmetric positive-definite matrix (n×n)
///
/// # Returns
/// Lower-triangular Cholesky factor L
///
/// # Errors
/// Returns `LinalgError::NonPositiveDefiniteError` if A is not positive definite.
///
/// # Examples
///
/// ```
/// use scirs2_core::ndarray::array;
/// use scirs2_linalg::generalized_eigen::cholesky_decomp;
///
/// let a = array![[4.0_f64, 2.0], [2.0, 3.0]];
/// let l = cholesky_decomp(&a.view()).expect("cholesky failed");
/// // Verify: L Lᵀ ≈ A
/// let lt = l.t().to_owned();
/// let prod = l.dot(&lt);
/// for i in 0..2 { for j in 0..2 { assert!((prod[[i,j]] - a[[i,j]]).abs() < 1e-12); } }
/// ```
pub fn cholesky_decomp<F: GenEigFloat>(a: &ArrayView2<F>) -> LinalgResult<Array2<F>> {
    let n = a.nrows();
    if n == 0 {
        return Err(LinalgError::DimensionError(
            "cholesky_decomp: empty matrix".into(),
        ));
    }
    if a.ncols() != n {
        return Err(LinalgError::ShapeError(
            "cholesky_decomp: matrix must be square".into(),
        ));
    }
    cholesky_lower(a, n)
}

/// Solve the symmetric generalized eigenvalue problem `Av = λBv` when B is SPD.
///
/// This is a convenience wrapper around [`GeneralizedEigen`] with the SPD flag set.
///
/// # Examples
///
/// ```
/// use scirs2_core::ndarray::array;
/// use scirs2_linalg::generalized_eigen::gen_eigh_spd;
///
/// let a = array![[2.0_f64, 1.0], [1.0, 2.0]];
/// let b = array![[3.0_f64, 1.0], [1.0, 3.0]];
/// let result = gen_eigh_spd(&a.view(), &b.view()).expect("solve failed");
/// assert_eq!(result.eigenvalues_re.len(), 2);
/// // Imaginary parts should all be zero
/// for &v in result.eigenvalues_im.iter() { assert!(v.abs() < 1e-10); }
/// ```
pub fn gen_eigh_spd<F: GenEigFloat>(
    a: &ArrayView2<F>,
    b: &ArrayView2<F>,
) -> LinalgResult<GeneralizedEigenResult<F>> {
    GeneralizedEigen::new().spd().solve(a, b)
}

/// Solve the general eigenvalue problem `Av = λBv` (B not necessarily SPD).
///
/// Uses B⁻¹A reduction followed by Hessenberg QR iteration.
///
/// # Examples
///
/// ```
/// use scirs2_core::ndarray::array;
/// use scirs2_linalg::generalized_eigen::gen_eig_general;
///
/// let a = array![[1.0_f64, 2.0], [0.0, 3.0]];
/// let b = array![[1.0_f64, 0.0], [0.0, 1.0]];
/// let result = gen_eig_general(&a.view(), &b.view()).expect("solve failed");
/// assert_eq!(result.eigenvalues_re.len(), 2);
/// ```
pub fn gen_eig_general<F: GenEigFloat>(
    a: &ArrayView2<F>,
    b: &ArrayView2<F>,
) -> LinalgResult<GeneralizedEigenResult<F>> {
    GeneralizedEigen::new().solve(a, b)
}

#[cfg(test)]
mod tests {
    use super::*;
    use scirs2_core::ndarray::array;

    #[test]
    fn test_cholesky_3x3_spd() {
        // SPD matrix A = [[4,2,0],[2,5,1],[0,1,3]]
        let a = array![[4.0_f64, 2.0, 0.0], [2.0, 5.0, 1.0], [0.0, 1.0, 3.0]];
        let l = cholesky_decomp(&a.view()).expect("cholesky_decomp failed");

        // Verify L is lower triangular
        for i in 0..3 {
            for j in (i + 1)..3 {
                assert!(l[[i, j]].abs() < 1e-12, "L is not lower triangular");
            }
        }

        // Verify L Lᵀ ≈ A
        let lt = l.t().to_owned();
        let prod = l.dot(&lt);
        for i in 0..3 {
            for j in 0..3 {
                let diff = (prod[[i, j]] - a[[i, j]]).abs();
                assert!(diff < 1e-10, "L Lᵀ ≠ A at ({i},{j}): diff = {diff}");
            }
        }
    }

    #[test]
    fn test_cholesky_not_spd() {
        // A non-positive-definite matrix
        let a = array![[1.0_f64, 2.0], [2.0, 1.0]];
        let result = cholesky_decomp(&a.view());
        assert!(
            matches!(result, Err(LinalgError::NonPositiveDefiniteError(_))),
            "Expected NonPositiveDefiniteError"
        );
    }

    #[test]
    fn test_gen_eigh_spd_2x2() {
        // Av = λBv with A=[[2,1],[1,2]], B=[[3,1],[1,3]]
        let a = array![[2.0_f64, 1.0], [1.0, 2.0]];
        let b = array![[3.0_f64, 1.0], [1.0, 3.0]];
        let result = GeneralizedEigen::new()
            .spd()
            .solve(&a.view(), &b.view())
            .expect("GeneralizedEigen::solve failed");

        assert_eq!(result.eigenvalues_re.len(), 2);
        // All imaginary parts must be zero for symmetric problem
        for &v in result.eigenvalues_im.iter() {
            assert!(v.abs() < 1e-8, "Expected real eigenvalues, got imag = {v}");
        }

        // Verify eigenvectors satisfy Av = λBv
        if let Some(ref vecs) = result.right_eigenvectors {
            for col in 0..2 {
                let lambda = result.eigenvalues_re[col];
                let v: Vec<f64> = (0..2).map(|i| vecs[[i, col]]).collect();
                // Compute Av and λBv
                let av: Vec<f64> = (0..2)
                    .map(|i| (0..2).map(|j| a[[i, j]] * v[j]).sum::<f64>())
                    .collect();
                let bv: Vec<f64> = (0..2)
                    .map(|i| (0..2).map(|j| b[[i, j]] * v[j]).sum::<f64>())
                    .collect();
                for i in 0..2 {
                    let diff = (av[i] - lambda * bv[i]).abs();
                    assert!(
                        diff < 1e-6,
                        "Eigenvector check failed at col {col}, row {i}: Av[i]={}, λBv[i]={}, diff={}",
                        av[i], lambda * bv[i], diff
                    );
                }
            }
        }
    }

    #[test]
    fn test_gen_eig_general_identity_b() {
        // B=I  →  generalized problem reduces to standard
        let a = array![[3.0_f64, 1.0], [1.0, 3.0]];
        let b = array![[1.0_f64, 0.0], [0.0, 1.0]];
        let result = GeneralizedEigen::new()
            .solve(&a.view(), &b.view())
            .expect("GeneralizedEigen::solve failed");

        assert_eq!(result.eigenvalues_re.len(), 2);
        let mut eigs: Vec<f64> = result.eigenvalues_re.iter().copied().collect();
        eigs.sort_by(|x, y| x.partial_cmp(y).unwrap_or(std::cmp::Ordering::Equal));
        // Eigenvalues of [[3,1],[1,3]] are 2 and 4
        assert!(
            (eigs[0] - 2.0).abs() < 1e-6,
            "Expected eigenvalue 2, got {}",
            eigs[0]
        );
        assert!(
            (eigs[1] - 4.0).abs() < 1e-6,
            "Expected eigenvalue 4, got {}",
            eigs[1]
        );
    }
}
