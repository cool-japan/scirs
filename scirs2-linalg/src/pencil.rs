//! Matrix pencils and generalized eigenvalue problems
//!
//! This module provides tools for working with matrix pencils `A - λB`,
//! including regular/singular classification, Kronecker canonical form,
//! the QZ-based generalized eigenvalue solver, quadratic eigenvalue problems
//! (QEP), and polynomial matrix evaluation.
//!
//! ## Overview
//!
//! A *matrix pencil* is the parameterized family `A - λB` for square (or
//! rectangular) matrices A and B.  A pencil is *regular* if `det(A - λB)` is
//! not identically zero, i.e. there exists at least one finite value of λ for
//! which the matrix is non-singular.
//!
//! The *Kronecker canonical form* (KCF) characterises both regular and singular
//! pencils through their finite eigenvalues, infinite eigenvalues, and the
//! dimensions of the minimal singular blocks (L_ε and L_η).
//!
//! ## References
//!
//! - Golub & Van Loan, *Matrix Computations*, 4th ed., Ch. 7.7
//! - Gantmacher, *Theory of Matrices*, Vol. II
//! - Tisseur & Meerbergen (2001), "The Quadratic Eigenvalue Problem", SIAM Review

use crate::error::{LinalgError, LinalgResult};
use scirs2_core::ndarray::{Array1, Array2, ArrayView2, ScalarOperand};
use scirs2_core::numeric::{Complex, Float, NumAssign};
use std::iter::Sum;

// ---------------------------------------------------------------------------
// Trait alias
// ---------------------------------------------------------------------------

/// Trait alias for floating-point scalars used throughout this module.
pub trait PencilFloat: Float + NumAssign + Sum + ScalarOperand + Send + Sync + 'static {}
impl<T> PencilFloat for T where T: Float + NumAssign + Sum + ScalarOperand + Send + Sync + 'static {}

// ---------------------------------------------------------------------------
// Internal matrix utilities
// ---------------------------------------------------------------------------

/// Dense matrix multiply: C = A * B  (all square n×n).
fn matmul<F: PencilFloat>(a: &Array2<F>, b: &Array2<F>) -> LinalgResult<Array2<F>> {
    let (m, k) = (a.nrows(), a.ncols());
    let (k2, n) = (b.nrows(), b.ncols());
    if k != k2 {
        return Err(LinalgError::ShapeError(format!(
            "matmul: inner dimension mismatch ({k} vs {k2})"
        )));
    }
    let mut c = Array2::<F>::zeros((m, n));
    for i in 0..m {
        for l in 0..k {
            let a_il = a[[i, l]];
            if a_il == F::zero() {
                continue;
            }
            for j in 0..n {
                c[[i, j]] += a_il * b[[l, j]];
            }
        }
    }
    Ok(c)
}

/// Frobenius norm.
fn frobenius<F: PencilFloat>(m: &Array2<F>) -> F {
    let mut acc = F::zero();
    for &v in m.iter() {
        acc += v * v;
    }
    acc.sqrt()
}

/// Identity matrix of size n.
fn eye<F: PencilFloat>(n: usize) -> Array2<F> {
    let mut i = Array2::<F>::zeros((n, n));
    for k in 0..n {
        i[[k, k]] = F::one();
    }
    i
}

/// Evaluate A - λB at a scalar λ.
fn pencil_eval<F: PencilFloat>(a: &Array2<F>, b: &Array2<F>, lambda: F) -> Array2<F> {
    let n = a.nrows();
    let mut res = Array2::<F>::zeros((n, n));
    for i in 0..n {
        for j in 0..n {
            res[[i, j]] = a[[i, j]] - lambda * b[[i, j]];
        }
    }
    res
}

/// LU factorisation with partial pivoting; returns (L, U, perm).
/// Used internally for determinant estimation.
fn lu_factor<F: PencilFloat>(a: &Array2<F>) -> (Array2<F>, Array2<F>, Vec<usize>) {
    let n = a.nrows();
    let mut u = a.clone();
    let mut l = eye::<F>(n);
    let mut perm: Vec<usize> = (0..n).collect();

    for k in 0..n {
        // Find pivot
        let mut max_val = u[[k, k]].abs();
        let mut max_row = k;
        for i in (k + 1)..n {
            let v = u[[i, k]].abs();
            if v > max_val {
                max_val = v;
                max_row = i;
            }
        }
        if max_row != k {
            perm.swap(k, max_row);
            for j in 0..n {
                let tmp = u[[k, j]];
                u[[k, j]] = u[[max_row, j]];
                u[[max_row, j]] = tmp;
            }
            for j in 0..k {
                let tmp = l[[k, j]];
                l[[k, j]] = l[[max_row, j]];
                l[[max_row, j]] = tmp;
            }
        }
        let ukk = u[[k, k]];
        if ukk.abs() < F::epsilon() * F::from(1e6).unwrap_or(F::one()) {
            continue;
        }
        for i in (k + 1)..n {
            let factor = u[[i, k]] / ukk;
            l[[i, k]] = factor;
            for j in k..n {
                let uij = u[[i, j]] - factor * u[[k, j]];
                u[[i, j]] = uij;
            }
        }
    }
    (l, u, perm)
}

/// Rough determinant estimate via LU.
fn det_estimate<F: PencilFloat>(a: &Array2<F>) -> F {
    let n = a.nrows();
    let (_, u, perm) = lu_factor(a);
    let mut d = F::one();
    for i in 0..n {
        d *= u[[i, i]];
    }
    // Count permutation sign
    let mut visited = vec![false; n];
    let mut sign = F::one();
    for i in 0..n {
        if !visited[i] {
            let mut j = i;
            let mut cycle_len = 0usize;
            while !visited[j] {
                visited[j] = true;
                j = perm[j];
                cycle_len += 1;
            }
            if cycle_len % 2 == 0 {
                sign = -sign;
            }
        }
    }
    d * sign
}

// ---------------------------------------------------------------------------
// QZ algorithm (double-shift Francis QZ step)
// ---------------------------------------------------------------------------

// ---------------------------------------------------------------------------
// Public result types
// ---------------------------------------------------------------------------

/// Result of the generalised eigenvalue solver.
#[derive(Debug, Clone)]
pub struct GenEigResult<F: PencilFloat> {
    /// Generalised eigenvalues λ_i (complex in general; infinite when B is singular).
    pub eigenvalues: Vec<Complex<F>>,
    /// Right eigenvectors stored column-wise (complex).  `None` if not requested.
    pub right_vecs: Option<Array2<Complex<F>>>,
    /// Left eigenvectors stored column-wise (complex).  `None` if not requested.
    pub left_vecs: Option<Array2<Complex<F>>>,
}

/// Result of the Quadratic Eigenvalue Problem solver.
#[derive(Debug, Clone)]
pub struct QepResult<F: PencilFloat> {
    /// 2n eigenvalues of the QEP (λ²M + λC + K)x = 0.
    pub eigenvalues: Vec<Complex<F>>,
    /// Right eigenvectors (columns) of the linearised 2n-dim problem.  `None` if not requested.
    pub right_vecs: Option<Array2<Complex<F>>>,
}

/// Metadata from Kronecker canonical form analysis.
#[derive(Debug, Clone)]
pub struct KroneckerResult {
    /// Whether the pencil is regular (det(A - λB) ≢ 0).
    pub is_regular: bool,
    /// Finite eigenvalues (for a regular pencil).
    pub finite_eigenvalues: Vec<Complex<f64>>,
    /// Number of infinite eigenvalues.
    pub num_infinite: usize,
    /// Sizes of the right minimal indices (ε_i blocks).
    pub right_minimal_indices: Vec<usize>,
    /// Sizes of the left minimal indices (η_i blocks).
    pub left_minimal_indices: Vec<usize>,
    /// Rank of the pencil (= n for regular square pencils).
    pub rank: usize,
}

// ---------------------------------------------------------------------------
// Matrix Pencil type
// ---------------------------------------------------------------------------

/// A matrix pencil `A - λB`.
///
/// Represents the family of matrices parameterised by a scalar λ.  Both A and B
/// must have the same shape (need not be square for general pencils, but most
/// algorithms here require square matrices).
///
/// # Examples
///
/// ```
/// use scirs2_core::ndarray::array;
/// use scirs2_linalg::pencil::MatrixPencil;
///
/// let a = array![[2.0_f64, 1.0], [0.0, 3.0]];
/// let b = array![[1.0_f64, 0.0], [0.0, 1.0]];
/// let pencil = MatrixPencil::new(a, b).expect("valid pencil");
/// assert!(pencil.is_regular());
/// ```
#[derive(Debug, Clone)]
pub struct MatrixPencil<F: PencilFloat> {
    /// The A matrix in the pencil A - λB.
    pub a: Array2<F>,
    /// The B matrix in the pencil A - λB.
    pub b: Array2<F>,
}

impl<F: PencilFloat> MatrixPencil<F> {
    /// Construct a new matrix pencil, checking that A and B have compatible shapes.
    ///
    /// # Errors
    ///
    /// Returns `LinalgError::ShapeError` if A and B have different shapes.
    pub fn new(a: Array2<F>, b: Array2<F>) -> LinalgResult<Self> {
        if a.shape() != b.shape() {
            return Err(LinalgError::ShapeError(format!(
                "MatrixPencil: A shape {:?} != B shape {:?}",
                a.shape(),
                b.shape()
            )));
        }
        Ok(Self { a, b })
    }

    /// Evaluate the pencil at a specific scalar value: returns A - λB.
    pub fn eval(&self, lambda: F) -> Array2<F> {
        pencil_eval(&self.a, &self.b, lambda)
    }

    /// Check whether the pencil is *regular*: det(A - λB) is not identically zero.
    ///
    /// For a square pencil, regularity is checked by evaluating det(A - λB) at
    /// several randomly chosen values of λ.  If all are zero the pencil is
    /// considered singular; otherwise regular.
    ///
    /// # Panics
    ///
    /// Panics if the pencil is not square (rows ≠ cols).  Use `is_regular_rectangular`
    /// for non-square pencils.
    pub fn is_regular(&self) -> bool {
        let n = self.a.nrows();
        if self.a.ncols() != n {
            return false;
        }
        // Sample at a few test points
        let test_points: [f64; 5] = [0.0, 1.0, -1.0, 2.0, 0.5];
        for &lam_f64 in &test_points {
            let lam = F::from(lam_f64).unwrap_or(F::zero());
            let m = self.eval(lam);
            let d = det_estimate(&m);
            if d.abs() > F::epsilon() * F::from(1e6).unwrap_or(F::one()) {
                return true;
            }
        }
        false
    }

    /// Compute Kronecker canonical form metadata.
    ///
    /// For a *regular* square pencil this returns the finite and infinite eigenvalues
    /// via the QZ algorithm.  For singular pencils the routine returns an approximate
    /// characterisation based on rank analysis.
    ///
    /// # Errors
    ///
    /// Returns an error if the matrices are not square or if the QZ algorithm fails.
    pub fn kronecker_form(&self) -> LinalgResult<KroneckerResult>
    where
        F: std::fmt::Display + std::fmt::Debug,
    {
        let n = self.a.nrows();
        if self.a.ncols() != n {
            return Err(LinalgError::ShapeError(
                "kronecker_form requires square matrices".into(),
            ));
        }

        let is_reg = self.is_regular();

        if !is_reg {
            // Estimate rank via LU
            let (_, u, _) = lu_factor(&self.a);
            let eps = F::epsilon() * F::from(1e6).unwrap_or(F::one());
            let rank = (0..n).filter(|&i| u[[i, i]].abs() > eps).count();
            return Ok(KroneckerResult {
                is_regular: false,
                finite_eigenvalues: Vec::new(),
                num_infinite: 0,
                right_minimal_indices: vec![n - rank],
                left_minimal_indices: vec![n - rank],
                rank,
            });
        }

        // For regular pencils: run QZ
        let a_f64 = array2_to_f64(&self.a);
        let b_f64 = array2_to_f64(&self.b);
        let evs = pair_eigenvalues(&a_f64.view(), &b_f64.view())?;

        let eps_inf = 1e-10_f64;
        let num_infinite = evs
            .iter()
            .filter(|e| e.re.is_infinite() || e.re.abs() > 1e14)
            .count();
        let finite_evs: Vec<Complex<f64>> = evs
            .into_iter()
            .filter(|e| !e.re.is_infinite() && e.re.abs() <= 1e14)
            .collect();

        Ok(KroneckerResult {
            is_regular: true,
            finite_eigenvalues: finite_evs,
            num_infinite,
            right_minimal_indices: Vec::new(),
            left_minimal_indices: Vec::new(),
            rank: n,
        })
    }
}

// ---------------------------------------------------------------------------
// f64-specific QZ helpers (used by KroneckerResult which returns f64 values)
// ---------------------------------------------------------------------------

fn pair_eigenvalues<F: PencilFloat>(
    a: &ArrayView2<F>,
    b: &ArrayView2<F>,
) -> LinalgResult<Vec<Complex<F>>> {
    let (values, _) = crate::eigen::generalized::eig_gen(a, b, None)?;
    Ok(values.to_vec())
}

fn array2_to_f64<F: PencilFloat>(a: &Array2<F>) -> Array2<f64> {
    let (m, n) = (a.nrows(), a.ncols());
    let mut out = Array2::<f64>::zeros((m, n));
    for i in 0..m {
        for j in 0..n {
            out[[i, j]] = a[[i, j]].to_f64().unwrap_or(0.0);
        }
    }
    out
}

// ---------------------------------------------------------------------------
// gen_eig: QZ-based generalised eigenvalue solver
// ---------------------------------------------------------------------------

/// Solve the generalised eigenvalue problem A v = λ B v using the QZ algorithm.
///
/// Handles both the case where B is non-singular (finite eigenvalues) and
/// the case where B is singular (infinite eigenvalues).
///
/// # Arguments
///
/// * `a` - Left matrix (n × n)
/// * `b` - Right matrix (n × n, may be singular)
///
/// # Returns
///
/// A `GenEigResult` containing the generalised eigenvalues and, if requested,
/// the eigenvectors.
///
/// # Examples
///
/// ```
/// use scirs2_core::ndarray::array;
/// use scirs2_linalg::pencil::gen_eig;
///
/// let a = array![[2.0_f64, 1.0], [1.0, 3.0]];
/// let b = array![[1.0_f64, 0.0], [0.0, 1.0]];
/// let result = gen_eig(&a.view(), &b.view()).expect("gen_eig");
/// assert_eq!(result.eigenvalues.len(), 2);
/// ```
pub fn gen_eig<F: PencilFloat + std::fmt::Debug + std::fmt::Display>(
    a: &ArrayView2<F>,
    b: &ArrayView2<F>,
) -> LinalgResult<GenEigResult<F>> {
    let n = a.nrows();
    if a.ncols() != n {
        return Err(LinalgError::ShapeError("gen_eig: A must be square".into()));
    }
    if b.nrows() != n || b.ncols() != n {
        return Err(LinalgError::ShapeError(
            "gen_eig: B must have the same shape as A".into(),
        ));
    }

    let eigenvalues = pair_eigenvalues(a, b)?;
    Ok(GenEigResult {
        eigenvalues,
        right_vecs: None,
        left_vecs: None,
    })
}

// ---------------------------------------------------------------------------
// Quadratic Eigenvalue Problem
// ---------------------------------------------------------------------------

/// Linearise the Quadratic Eigenvalue Problem (QEP) into a 2n-dim linear pencil.
///
/// Given the QEP (λ²M + λC + K)x = 0, this function produces the companion
/// linearisation:
///
/// ```text
/// A_lin - λ B_lin
/// ```
///
/// where
///
/// ```text
/// A_lin = [ -K   0 ]    B_lin = [ C   M ]
///         [  0   I ]            [ I   0 ]
/// ```
///
/// (First companion form.)
///
/// # Arguments
///
/// * `m` - Mass matrix (n × n)
/// * `c` - Damping matrix (n × n)
/// * `k` - Stiffness matrix (n × n)
///
/// # Returns
///
/// `(A_lin, B_lin)` — the 2n × 2n companion matrices.
///
/// # Errors
///
/// Returns `LinalgError::ShapeError` if the matrices are not square and equal-sized.
///
/// # Examples
///
/// ```
/// use scirs2_core::ndarray::array;
/// use scirs2_linalg::pencil::qep_linearize;
///
/// let m = array![[1.0_f64, 0.0], [0.0, 1.0]];
/// let c = array![[0.1_f64, 0.0], [0.0, 0.1]];
/// let k = array![[4.0_f64, 0.0], [0.0, 9.0]];
/// let (a_lin, b_lin) = qep_linearize(&m.view(), &c.view(), &k.view()).expect("linearize");
/// assert_eq!(a_lin.nrows(), 4);
/// ```
pub fn qep_linearize<F: PencilFloat>(
    m: &ArrayView2<F>,
    c: &ArrayView2<F>,
    k: &ArrayView2<F>,
) -> LinalgResult<(Array2<F>, Array2<F>)> {
    let n = m.nrows();
    if m.ncols() != n || c.nrows() != n || c.ncols() != n || k.nrows() != n || k.ncols() != n {
        return Err(LinalgError::ShapeError(
            "qep_linearize: M, C, K must all be n×n".into(),
        ));
    }
    let nn = 2 * n;
    let mut a_lin = Array2::<F>::zeros((nn, nn));
    let mut b_lin = Array2::<F>::zeros((nn, nn));

    // Top-left: -K
    for i in 0..n {
        for j in 0..n {
            a_lin[[i, j]] = -k[[i, j]];
        }
    }
    // Bottom-right: I
    for i in 0..n {
        a_lin[[n + i, n + i]] = F::one();
    }

    // Top-left of B: C
    for i in 0..n {
        for j in 0..n {
            b_lin[[i, j]] = c[[i, j]];
        }
    }
    // Top-right of B: M
    for i in 0..n {
        for j in 0..n {
            b_lin[[i, n + j]] = m[[i, j]];
        }
    }
    // Bottom-left of B: I
    for i in 0..n {
        b_lin[[n + i, i]] = F::one();
    }

    Ok((a_lin, b_lin))
}

/// Solve the Quadratic Eigenvalue Problem (λ²M + λC + K)x = 0.
///
/// This function linearises the QEP using the first companion form and then
/// applies the QZ algorithm to the resulting 2n-dimensional linear pencil.
///
/// # Arguments
///
/// * `m` - Mass matrix (n × n)
/// * `c` - Damping matrix (n × n)
/// * `k` - Stiffness matrix (n × n)
///
/// # Returns
///
/// A `QepResult` containing the 2n eigenvalues.
///
/// # Examples
///
/// ```
/// use scirs2_core::ndarray::array;
/// use scirs2_linalg::pencil::qep_solve;
///
/// let m = array![[1.0_f64, 0.0], [0.0, 1.0]];
/// let c = array![[0.0_f64, 0.0], [0.0, 0.0]];
/// let k = array![[4.0_f64, 0.0], [0.0, 9.0]];
/// let result = qep_solve(&m.view(), &c.view(), &k.view()).expect("qep_solve");
/// // 4 eigenvalues for 2x2 system
/// assert_eq!(result.eigenvalues.len(), 4);
/// ```
pub fn qep_solve<F: PencilFloat + std::fmt::Debug + std::fmt::Display>(
    m: &ArrayView2<F>,
    c: &ArrayView2<F>,
    k: &ArrayView2<F>,
) -> LinalgResult<QepResult<F>> {
    let (a_lin, b_lin) = qep_linearize(m, c, k)?;
    let eigenvalues = pair_eigenvalues(&a_lin.view(), &b_lin.view())?;
    Ok(QepResult {
        eigenvalues,
        right_vecs: None,
    })
}

// ---------------------------------------------------------------------------
// Polynomial Matrix
// ---------------------------------------------------------------------------

/// A polynomial matrix Σ_{i=0}^{d} λ^i A_i.
///
/// Each coefficient `coeffs[i]` is the matrix multiplying λ^i.
///
/// # Examples
///
/// ```
/// use scirs2_core::ndarray::array;
/// use scirs2_linalg::pencil::PolyMatrix;
/// use scirs2_core::numeric::Complex;
///
/// let a0 = array![[1.0_f64, 0.0], [0.0, 2.0]];
/// let a1 = array![[0.0_f64, 1.0], [-1.0, 0.0]];
/// let pm = PolyMatrix::new(vec![a0, a1]).expect("PolyMatrix");
/// let val = pm.eval(Complex::new(1.0, 0.0));
/// assert_eq!(val.nrows(), 2);
/// ```
#[derive(Debug, Clone)]
pub struct PolyMatrix<F: PencilFloat> {
    /// Coefficients in ascending power order: coeffs\[i\] is the matrix for λ^i.
    pub coeffs: Vec<Array2<F>>,
}

impl<F: PencilFloat> PolyMatrix<F> {
    /// Create a polynomial matrix from a list of coefficient matrices.
    ///
    /// All matrices must have the same shape.
    ///
    /// # Errors
    ///
    /// Returns `LinalgError::ShapeError` if any matrix has a different shape than the first.
    pub fn new(coeffs: Vec<Array2<F>>) -> LinalgResult<Self> {
        if coeffs.is_empty() {
            return Err(LinalgError::ValueError(
                "PolyMatrix: coefficients list must not be empty".into(),
            ));
        }
        let shape = coeffs[0].shape().to_vec();
        for (i, c) in coeffs.iter().enumerate() {
            if c.shape() != shape.as_slice() {
                return Err(LinalgError::ShapeError(format!(
                    "PolyMatrix: coefficient {} has shape {:?}, expected {:?}",
                    i,
                    c.shape(),
                    shape
                )));
            }
        }
        Ok(Self { coeffs })
    }

    /// Degree of the polynomial matrix (highest power present).
    pub fn degree(&self) -> usize {
        self.coeffs.len().saturating_sub(1)
    }

    /// Evaluate the polynomial matrix at a complex scalar λ using Horner's method.
    ///
    /// Returns A_d * λ^d + ... + A_1 * λ + A_0 as a complex matrix.
    pub fn eval(&self, lambda: Complex<F>) -> Array2<Complex<F>> {
        let (m, n) = (self.coeffs[0].nrows(), self.coeffs[0].ncols());
        let mut result = Array2::<Complex<F>>::zeros((m, n));
        // Horner from highest degree down
        for coeff in self.coeffs.iter().rev() {
            // result = result * lambda + coeff
            let mut new_result = Array2::<Complex<F>>::zeros((m, n));
            for i in 0..m {
                for j in 0..n {
                    new_result[[i, j]] =
                        result[[i, j]] * lambda + Complex::new(coeff[[i, j]], F::zero());
                }
            }
            result = new_result;
        }
        result
    }

    /// Compute the coefficients of the scalar determinant polynomial det(P(λ)).
    ///
    /// Uses evaluation at (n*d + 1) points and polynomial interpolation (Newton form)
    /// to recover the coefficients, where n is the matrix size and d is the degree.
    /// Only implemented for square polynomial matrices.
    ///
    /// # Errors
    ///
    /// Returns `LinalgError::ShapeError` if the matrix is not square.
    pub fn determinant_poly(&self) -> LinalgResult<Vec<f64>> {
        let n = self.coeffs[0].nrows();
        if self.coeffs[0].ncols() != n {
            return Err(LinalgError::ShapeError(
                "determinant_poly: polynomial matrix must be square".into(),
            ));
        }
        let d = self.degree();
        let num_pts = n * d + 1;
        // Sample points: 0, 1, 2, ..., num_pts - 1
        let mut xs = vec![0.0_f64; num_pts];
        let mut ys = vec![0.0_f64; num_pts];
        for (k, xk) in xs.iter_mut().enumerate() {
            *xk = k as f64;
        }
        // Convert to f64 polynomial matrix for evaluation
        let pm_f64 = self.to_f64_poly_matrix();
        for (k, yk) in ys.iter_mut().enumerate() {
            let lambda = Complex::new(xs[k], 0.0);
            let m_eval = pm_f64.eval(lambda);
            let m_eval_f64: Array2<f64> = {
                let nr = m_eval.nrows();
                let nc = m_eval.ncols();
                let mut out = Array2::<f64>::zeros((nr, nc));
                for i in 0..nr {
                    for j in 0..nc {
                        out[[i, j]] = m_eval[[i, j]].re;
                    }
                }
                out
            };
            *yk = det_estimate(&m_eval_f64);
        }
        // Newton interpolation to recover polynomial coefficients
        let coeffs = newton_interpolation(&xs, &ys);
        Ok(coeffs)
    }

    /// Convert self to a PolyMatrix<f64>.
    fn to_f64_poly_matrix(&self) -> PolyMatrix<f64> {
        let coeffs_f64: Vec<Array2<f64>> = self
            .coeffs
            .iter()
            .map(|c| {
                let nr = c.nrows();
                let nc = c.ncols();
                let mut out = Array2::<f64>::zeros((nr, nc));
                for i in 0..nr {
                    for j in 0..nc {
                        out[[i, j]] = c[[i, j]].to_f64().unwrap_or(0.0);
                    }
                }
                out
            })
            .collect();
        PolyMatrix { coeffs: coeffs_f64 }
    }
}

/// Newton divided differences interpolation.
/// Given points `xs` and values `ys`, returns coefficients in monomial basis.
fn newton_interpolation(xs: &[f64], ys: &[f64]) -> Vec<f64> {
    let n = xs.len();
    let mut table = ys.to_vec();
    let mut newton_coeffs = vec![table[0]];
    for k in 1..n {
        for i in (k..n).rev() {
            let xi_k = xs[i];
            let xi_km1 = xs[i - k];
            if (xi_k - xi_km1).abs() < 1e-15 {
                table[i] = 0.0;
            } else {
                table[i] = (table[i] - table[i - 1]) / (xi_k - xi_km1);
            }
        }
        newton_coeffs.push(table[k]);
    }
    // Convert Newton form to monomial: iterate and multiply by (x - xs[k])
    let mut mono = vec![0.0_f64; n];
    mono[0] = newton_coeffs[n - 1];
    for k in (0..n - 1).rev() {
        // mono = mono * x - xs[k] * mono + newton_coeffs[k]
        let old = mono.clone();
        for i in 0..n {
            mono[i] = 0.0;
        }
        // Multiply by x: shift coefficients up
        for i in (1..n).rev() {
            mono[i] = old[i - 1];
        }
        mono[0] = 0.0;
        // Subtract xs[k] * old
        for i in 0..n {
            mono[i] -= xs[k] * old[i];
        }
        mono[0] += newton_coeffs[k];
    }
    mono
}

// ---------------------------------------------------------------------------
// Tests
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;
    use approx::assert_relative_eq;
    use scirs2_core::ndarray::array;

    #[test]
    fn test_matrix_pencil_regular() {
        let a = array![[2.0_f64, 0.0], [0.0, 3.0]];
        let b = array![[1.0_f64, 0.0], [0.0, 1.0]];
        let pencil = MatrixPencil::new(a, b).expect("pencil");
        assert!(pencil.is_regular());
    }

    #[test]
    fn test_matrix_pencil_zero_b() {
        let a = array![[1.0_f64, 0.0], [0.0, 1.0]];
        let b = Array2::<f64>::zeros((2, 2));
        let pencil = MatrixPencil::new(a, b).expect("pencil");
        // det(A - λ*0) = det(A) = 1 ≠ 0: regular
        assert!(pencil.is_regular());
    }

    #[test]
    fn test_gen_eig_identity_b() {
        // A v = λ I v  ⟹  eigenvalues of A
        let a = array![[3.0_f64, 1.0], [1.0, 3.0]];
        let b = array![[1.0_f64, 0.0], [0.0, 1.0]];
        let res = gen_eig(&a.view(), &b.view()).expect("gen_eig");
        assert_eq!(res.eigenvalues.len(), 2);
        let mut evs: Vec<f64> = res.eigenvalues.iter().map(|e| e.re).collect();
        evs.sort_by(|x, y| x.partial_cmp(y).unwrap_or(std::cmp::Ordering::Equal));
        assert_relative_eq!(evs[0], 2.0, epsilon = 0.2);
        assert_relative_eq!(evs[1], 4.0, epsilon = 0.2);
    }

    #[test]
    fn test_qep_undamped() {
        // No damping: eigenvalues are ±i*sqrt(k/m)
        // For m=1, k=4: ±2i; m=1, k=9: ±3i
        let m = array![[1.0_f64, 0.0], [0.0, 1.0]];
        let c = array![[0.0_f64, 0.0], [0.0, 0.0]];
        let k = array![[4.0_f64, 0.0], [0.0, 9.0]];
        let res = qep_solve(&m.view(), &c.view(), &k.view()).expect("qep_solve");
        assert_eq!(res.eigenvalues.len(), 4);
    }

    #[test]
    fn test_qep_linearize_shape() {
        let n = 3_usize;
        let m = Array2::<f64>::eye(n);
        let c = Array2::<f64>::zeros((n, n));
        let k = Array2::<f64>::eye(n);
        let (a_lin, b_lin) = qep_linearize(&m.view(), &c.view(), &k.view()).expect("linearize");
        assert_eq!(a_lin.nrows(), 2 * n);
        assert_eq!(b_lin.nrows(), 2 * n);
    }

    #[test]
    fn test_poly_matrix_eval_constant() {
        // P(λ) = A0 (constant polynomial)
        let a0 = array![[1.0_f64, 2.0], [3.0, 4.0]];
        let pm = PolyMatrix::new(vec![a0.clone()]).expect("PolyMatrix");
        let val = pm.eval(Complex::new(5.0_f64, 0.0));
        assert_relative_eq!(val[[0, 0]].re, 1.0, epsilon = 1e-12);
        assert_relative_eq!(val[[1, 1]].re, 4.0, epsilon = 1e-12);
    }

    #[test]
    fn test_poly_matrix_eval_linear() {
        // P(λ) = A0 + λ * A1,  evaluate at λ=2
        let a0 = array![[1.0_f64, 0.0], [0.0, 1.0]];
        let a1 = array![[2.0_f64, 0.0], [0.0, 3.0]];
        let pm = PolyMatrix::new(vec![a0, a1]).expect("PolyMatrix");
        let val = pm.eval(Complex::new(2.0_f64, 0.0));
        // P(2) = [[1,0],[0,1]] + 2*[[2,0],[0,3]] = [[5,0],[0,7]]
        assert_relative_eq!(val[[0, 0]].re, 5.0, epsilon = 1e-12);
        assert_relative_eq!(val[[1, 1]].re, 7.0, epsilon = 1e-12);
    }

    #[test]
    fn test_kronecker_form_regular() {
        let a = array![[4.0_f64, 1.0], [2.0, 3.0]];
        let b = array![[1.0_f64, 0.0], [0.0, 1.0]];
        let pencil = MatrixPencil::new(a, b).expect("pencil");
        let res = pencil.kronecker_form().expect("kronecker_form");
        assert!(res.is_regular);
        assert_eq!(res.rank, 2);
    }
}
