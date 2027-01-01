//! Symmetric eigenvalue solvers for sparse matrices
//!
//! This module provides specialized eigenvalue solvers optimized for
//! symmetric sparse matrices, including basic and shift-invert methods.

use super::lanczos::{EigenResult, LanczosOptions};
use super::restarted::{self, Eigenpairs, Request, Target};
use super::sparse_lu::{Pivoting, SparseLu};
use crate::error::{SparseError, SparseResult};
use crate::linalg::krylov_core::{axpy, dot, Apply};
use crate::sym_csr::SymCsrMatrix;
use scirs2_core::numeric::{Complex, Float, SparseElement};
use std::fmt::Debug;
use std::ops::{Add, Div, Mul, Sub};

/// Find eigenvalues and eigenvectors of a symmetric matrix using the Lanczos algorithm
///
/// The eigenvalue that is wanted most comes first: "LA" gives descending, "SA"
/// ascending values, "LM" and "SM" the same by modulus. "SM" factorises the
/// matrix. `options.max_subspace_size` is where the dimension of the subspace
/// starts; it grows while an eigenvalue converges slowly.
///
/// # Arguments
///
/// * `matrix` - The symmetric sparse matrix
/// * `k` - Number of eigenvalues to compute (optional, defaults to 6)
/// * `which` - Which eigenvalues to compute: "LA" (largest algebraic), "SA" (smallest algebraic), etc.
/// * `options` - Additional options for the Lanczos algorithm
///
/// # Returns
///
/// Eigenvalue computation result with the requested eigenvalues and eigenvectors
///
/// # Examples
///
/// ```
/// use scirs2_sparse::linalg::eigsh;
/// use scirs2_sparse::sym_csr::SymCsrMatrix;
///
/// // Symmetric 2x2 matrix stored as lower triangle: (0,0)=4, (1,0)=2, (1,1)=5
/// let data = vec![4.0, 2.0, 5.0];
/// let indptr = vec![0, 1, 3];
/// let indices = vec![0, 0, 1];
/// let matrix = SymCsrMatrix::new(data, indptr, indices, (2, 2)).expect("Operation failed");
///
/// // Find the 2 largest eigenvalues
/// let result = eigsh(&matrix, Some(2), Some("LA"), None).expect("Operation failed");
/// ```
#[allow(dead_code)]
pub fn eigsh<T>(
    matrix: &SymCsrMatrix<T>,
    k: Option<usize>,
    which: Option<&str>,
    options: Option<LanczosOptions>,
) -> SparseResult<EigenResult<T>>
where
    T: Float
        + Debug
        + Copy
        + Add<Output = T>
        + Sub<Output = T>
        + Mul<Output = T>
        + Div<Output = T>
        + std::iter::Sum
        + scirs2_core::simd_ops::SimdUnifiedOps
        + SparseElement
        + PartialOrd
        + Send
        + Sync
        + 'static,
{
    let opts = options.unwrap_or_default();
    let k = k.unwrap_or(opts.numeigenvalues);
    let target = Target::parse(which.unwrap_or("LA"))?;
    let (n, m) = matrix.shape();
    if n != m {
        return Err(SparseError::ValueError(
            "Matrix must be square for eigenvalue computation".to_string(),
        ));
    }
    symmetric_pencil(&symmetric_triplets(matrix), None, n, k, target, &opts)
}

/// Find eigenvalues near a target value using shift-and-invert mode
///
/// This function computes eigenvalues of a symmetric matrix that are closest
/// to a specified target value (sigma) using the shift-and-invert transformation.
/// It solves (A - sigma*I)^(-1)*x = mu*x and transforms back to get eigenvalues
/// lambda = sigma + 1/mu.
///
/// # Arguments
///
/// * `matrix` - The symmetric sparse matrix
/// * `sigma` - The shift value (target eigenvalue)
/// * `k` - Number of eigenvalues to compute (default: 6)
/// * `which` - Which eigenvalues of the transformed operator to compute (default: "LM",
///   the ones closest to sigma)
/// * `options` - Additional options for the solver
///
/// # Returns
///
/// Eigenvalue computation result with eigenvalues near sigma
///
/// # Examples
///
/// ```
/// use scirs2_sparse::linalg::eigsh_shift_invert;
/// use scirs2_sparse::sym_csr::SymCsrMatrix;
///
/// // Symmetric 2x2 matrix stored as lower triangle
/// let data = vec![4.0, 2.0, 5.0];
/// let indptr = vec![0, 1, 3];
/// let indices = vec![0, 0, 1];
/// let matrix = SymCsrMatrix::new(data, indptr, indices, (2, 2)).expect("Operation failed");
///
/// // Find eigenvalues near 2.5
/// let result = eigsh_shift_invert(&matrix, 2.5, Some(2), None, None).expect("Operation failed");
/// ```
#[allow(dead_code)]
pub fn eigsh_shift_invert<T>(
    matrix: &SymCsrMatrix<T>,
    sigma: T,
    k: Option<usize>,
    which: Option<&str>,
    options: Option<LanczosOptions>,
) -> SparseResult<EigenResult<T>>
where
    T: Float
        + Debug
        + Copy
        + Add<Output = T>
        + Sub<Output = T>
        + Mul<Output = T>
        + Div<Output = T>
        + std::iter::Sum
        + scirs2_core::simd_ops::SimdUnifiedOps
        + SparseElement
        + PartialOrd
        + Send
        + Sync
        + 'static,
{
    let (n, m) = matrix.shape();
    if n != m {
        return Err(SparseError::ValueError(
            "Matrix must be square for eigenvalue computation".to_string(),
        ));
    }
    shift_invert_pencil(
        &symmetric_triplets(matrix),
        None,
        n,
        Transform::ShiftInvert(sigma),
        k.unwrap_or(6),
        Target::parse(which.unwrap_or("LM"))?,
        &options.unwrap_or_default(),
    )
}

/// Enhanced symmetric eigenvalue solver with additional features
///
/// This function provides an enhanced interface to symmetric eigenvalue
/// computation with additional options for performance and accuracy.
///
/// # Arguments
///
/// * `matrix` - The symmetric sparse matrix
/// * `sigma` - Optional shift value for shift-invert mode
/// * `k` - Number of eigenvalues to compute
/// * `which` - Which eigenvalues to compute
/// * `mode` - Solution mode: "normal" (shift and invert), "buckling" (for a
///   positive definite matrix), "cayley"
/// * `return_eigenvectors` - Whether to compute eigenvectors
/// * `options` - Additional options for the solver
///
/// # Returns
///
/// Enhanced eigenvalue computation result
#[allow(dead_code)]
#[allow(clippy::too_many_arguments)]
pub fn eigsh_shift_invert_enhanced<T>(
    matrix: &SymCsrMatrix<T>,
    sigma: T,
    k: Option<usize>,
    which: Option<&str>,
    mode: Option<&str>,
    return_eigenvectors: Option<bool>,
    options: Option<LanczosOptions>,
) -> SparseResult<EigenResult<T>>
where
    T: Float
        + Debug
        + Copy
        + Add<Output = T>
        + Sub<Output = T>
        + Mul<Output = T>
        + Div<Output = T>
        + std::iter::Sum
        + scirs2_core::simd_ops::SimdUnifiedOps
        + SparseElement
        + PartialOrd
        + Send
        + Sync
        + 'static,
{
    let (n, m) = matrix.shape();
    if n != m {
        return Err(SparseError::ValueError(
            "Matrix must be square for eigenvalue computation".to_string(),
        ));
    }
    let mut opts = options.unwrap_or_default();
    opts.compute_eigenvectors = return_eigenvectors.unwrap_or(opts.compute_eigenvectors);
    shift_invert_pencil(
        &symmetric_triplets(matrix),
        None,
        n,
        Transform::parse(mode.unwrap_or("normal"), sigma)?,
        k.unwrap_or(6),
        Target::parse(which.unwrap_or("LM"))?,
        &opts,
    )
}

/// The elements of a matrix: row, column, value.
pub(crate) type Triplets<T> = Vec<(usize, usize, T)>;

/// All elements of a symmetric matrix of which one triangle is stored.
pub(super) fn symmetric_triplets<T: Float + SparseElement + Debug + Copy>(
    matrix: &SymCsrMatrix<T>,
) -> Triplets<T> {
    let mut triplets = Vec::with_capacity(2 * matrix.data.len());
    for i in 0..matrix.shape.0 {
        for k in matrix.indptr[i]..matrix.indptr[i + 1] {
            let (j, v) = (matrix.indices[k], matrix.data[k]);
            triplets.push((i, j, v));
            if i != j {
                triplets.push((j, i, v));
            }
        }
    }
    triplets
}

pub(crate) fn multiply<T: Float>(triplets: &Triplets<T>, x: &[T]) -> Vec<T> {
    let mut y = vec![T::zero(); x.len()];
    for &(i, j, v) in triplets {
        y[i] = y[i] + v * x[j];
    }
    y
}

fn request<T: Float>(count: usize, target: Target, options: &LanczosOptions) -> Request<T> {
    Request {
        count,
        target,
        subspace: options.max_subspace_size.max(2 * count + 10),
        grow: true,
        max_restarts: options.max_iter,
        tolerance: T::from(options.tol).unwrap_or_else(T::epsilon),
    }
}

/// Spectral transformations of `A x = λ B x` with the shift σ (R. G. Grimes,
/// J. G. Lewis, H. D. Simon, SIAM J. Matrix Anal. Appl. 15, 1994, 228-272).
#[derive(Debug, Clone, Copy)]
pub(crate) enum Transform<T> {
    /// `(A - σB)⁻¹ B` with the eigenvalues `1 / (λ - σ)`, for a positive definite B
    ShiftInvert(T),
    /// `(A - σB)⁻¹ A` with the eigenvalues `λ / (λ - σ)`, for a positive definite A
    Buckling(T),
    /// `(A - σB)⁻¹ (A + σB)` with the eigenvalues `(λ + σ) / (λ - σ)`, for a
    /// positive definite B
    Cayley(T),
}

impl<T: Float> Transform<T> {
    pub(super) fn parse(mode: &str, sigma: T) -> SparseResult<Self> {
        let transform = match mode {
            "normal" | "standard" => return Ok(Self::ShiftInvert(sigma)),
            "buckling" => Self::Buckling(sigma),
            "cayley" => Self::Cayley(sigma),
            _ => {
                return Err(SparseError::ValueError(format!(
                    "Unknown mode '{mode}'. Supported modes: normal, buckling, cayley"
                )))
            }
        };
        if sigma == T::zero() {
            return Err(SparseError::ValueError(format!(
                "The mode '{mode}' needs a shift sigma other than zero"
            )));
        }
        Ok(transform)
    }

    fn sigma(self) -> T {
        match self {
            Self::ShiftInvert(s) | Self::Buckling(s) | Self::Cayley(s) => s,
        }
    }

    /// The eigenvalue λ for an eigenvalue of the transformed operator.
    fn back(self, mu: T) -> T {
        let one = T::one();
        match self {
            Self::ShiftInvert(s) => s + one / mu,
            Self::Buckling(s) => s * mu / (mu - one),
            Self::Cayley(s) => s * (mu + one) / (mu - one),
        }
    }
}

fn positive_definite<T: Float>(n: usize, matrix: &Triplets<T>) -> SparseResult<SparseLu<T>> {
    SparseLu::new(n, matrix, Pivoting::PositiveDiagonal)
}

/// `v ↦ B v`, which is `v` without `b`.
fn apply_or_copy<T: Float>(b: Option<&Triplets<T>>, v: &[T]) -> Vec<T> {
    b.map_or_else(|| v.to_vec(), |b| multiply(b, v))
}

/// Eigenvalues of `A x = λ B x`, or of `A` without `b`, where both are
/// symmetric and B is positive definite. The vectors satisfy `xᵀ B x = 1`.
pub(crate) fn symmetric_pairs<T: Float + Debug + Copy>(
    a: &Triplets<T>,
    b: Option<&Triplets<T>>,
    n: usize,
    start: Option<&[T]>,
    request: &Request<T>,
) -> SparseResult<Eigenpairs<T>> {
    let apply_b = |x: &[T]| Ok(apply_or_copy(b, x));
    let metric = b.map(|_| &apply_b as Apply<T>);

    if request.target == Target::SmallestMagnitude {
        // A Krylov space approximates the middle of a spectrum badly, its
        // image under the inverse well.
        let near_zero = Request {
            target: Target::LargestMagnitude,
            ..*request
        };
        let largest = a.iter().fold(T::zero(), |m, &(_, _, v)| m.max(v.abs()));
        let zero = Transform::ShiftInvert(T::zero());
        return match shift_invert_pairs(a, b, n, zero, start, &near_zero) {
            Err(SparseError::SingularMatrix(_)) if largest > T::zero() => {
                // Zero is an eigenvalue. Close to the shift the order by the
                // distance from it and the order by modulus can differ.
                let more = Request {
                    count: (request.count + 2).min(n),
                    ..near_zero
                };
                let nudge = Transform::ShiftInvert(T::epsilon().sqrt() * largest);
                let mut pairs = shift_invert_pairs(a, b, n, nudge, start, &more)?;
                // The huge image of zero spoils the other values; their vectors
                // are good enough for Rayleigh quotients.
                for (value, x) in pairs.values.iter_mut().zip(&pairs.vectors) {
                    *value = dot(x, &multiply(a, x)) / dot(x, &apply_or_copy(b, x));
                }
                let values: Vec<Complex<T>> = pairs
                    .values
                    .iter()
                    .map(|&v| Complex::new(v, T::zero()))
                    .collect();
                let mut order = request.target.order(&values);
                order.truncate(request.count);
                Ok(pairs.select(&order))
            }
            other => other,
        };
    }
    match b {
        None => restarted::lanczos(n, &|x: &[T]| Ok(multiply(a, x)), None, start, request),
        Some(b) => {
            let lu = positive_definite(n, b)?;
            let operator = |x: &[T]| Ok(lu.solve(&multiply(a, x)));
            restarted::lanczos(n, &operator, metric, start, request)
        }
    }
}

/// Eigenvalues of `A x = λ B x` by way of a transformed operator, whose
/// eigenvalues `request.target` refers to.
pub(crate) fn shift_invert_pairs<T: Float + Debug + Copy>(
    a: &Triplets<T>,
    b: Option<&Triplets<T>>,
    n: usize,
    transform: Transform<T>,
    start: Option<&[T]>,
    request: &Request<T>,
) -> SparseResult<Eigenpairs<T>> {
    let sigma = transform.sigma();
    let apply_a = |x: &[T]| Ok(multiply(a, x));
    let apply_b = |x: &[T]| Ok(apply_or_copy(b, x));
    let mut shifted = a.clone();
    match b {
        Some(b) => shifted.extend(b.iter().map(|&(i, j, v)| (i, j, -sigma * v))),
        None => shifted.extend((0..n).map(|i| (i, i, -sigma))),
    }
    let metric = match (transform, b) {
        (Transform::Buckling(_), _) => {
            positive_definite(n, a)?;
            Some(&apply_a as Apply<T>)
        }
        (_, Some(b)) => {
            positive_definite(n, b)?;
            Some(&apply_b as Apply<T>)
        }
        (_, None) => None,
    };
    let lu = SparseLu::new(n, &shifted, Pivoting::Partial)?;
    let operator = |x: &[T]| {
        let y = match transform {
            Transform::ShiftInvert(_) => apply_or_copy(b, x),
            Transform::Buckling(_) => multiply(a, x),
            Transform::Cayley(s) => {
                let mut y = multiply(a, x);
                axpy(s, &apply_or_copy(b, x), &mut y);
                y
            }
        };
        Ok(lu.solve(&y))
    };
    let mut pairs = restarted::lanczos(n, &operator, metric, start, request)?;
    for value in &mut pairs.values {
        *value = transform.back(*value);
        if !value.is_finite() {
            return Err(SparseError::ComputationError(
                "An eigenvalue is infinite: the matrix B is singular".to_string(),
            ));
        }
    }
    Ok(pairs)
}

/// The public result: with the residuals of `A x = λ B x`.
fn finish<T: Float + Debug + Copy>(
    pairs: Eigenpairs<T>,
    a: &Triplets<T>,
    b: Option<&Triplets<T>>,
    options: &LanczosOptions,
) -> SparseResult<EigenResult<T>> {
    let apply_b = |x: &[T]| Ok(apply_or_copy(b, x));
    EigenResult::from_pairs(
        pairs,
        &|x: &[T]| Ok(multiply(a, x)),
        b.map(|_| &apply_b as Apply<T>),
        options.compute_eigenvectors,
    )
}

/// See [`symmetric_pairs`].
pub(super) fn symmetric_pencil<T: Float + Debug + Copy>(
    a: &Triplets<T>,
    b: Option<&Triplets<T>>,
    n: usize,
    k: usize,
    target: Target,
    options: &LanczosOptions,
) -> SparseResult<EigenResult<T>> {
    let pairs = symmetric_pairs(a, b, n, None, &request(k.min(n), target, options))?;
    finish(pairs, a, b, options)
}

/// See [`shift_invert_pairs`].
pub(super) fn shift_invert_pencil<T: Float + Debug + Copy>(
    a: &Triplets<T>,
    b: Option<&Triplets<T>>,
    n: usize,
    transform: Transform<T>,
    k: usize,
    target: Target,
    options: &LanczosOptions,
) -> SparseResult<EigenResult<T>> {
    let request = request(k.min(n), target, options);
    let pairs = shift_invert_pairs(a, b, n, transform, None, &request)?;
    finish(pairs, a, b, options)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::sym_csr::SymCsrMatrix;

    #[test]
    fn test_eigsh_basic() {
        // Create a simple 3x3 symmetric matrix
        let data = vec![4.0, 2.0, 3.0, 5.0, 1.0];
        let indptr = vec![0, 1, 3, 5];
        let indices = vec![0, 0, 1, 1, 2];
        let matrix = SymCsrMatrix::new(data, indptr, indices, (3, 3)).expect("Operation failed");

        let result = eigsh(&matrix, Some(2), Some("LA"), None).expect("Operation failed");

        // Check that we got results (convergence may vary)
        assert!(!result.eigenvalues.is_empty());
        assert!(result.eigenvalues.len() <= 2);
        assert!(result.eigenvalues[0].is_finite());
    }

    #[test]
    fn test_eigsh_different_which() {
        // Create 2x2 matrix storing only lower triangular part
        let data = vec![2.0, 1.0, 2.0]; // diagonal and lower elements
        let indptr = vec![0, 1, 3]; // row pointers
        let indices = vec![0, 0, 1]; // column indices
        let matrix = SymCsrMatrix::new(data, indptr, indices, (2, 2)).expect("Operation failed");

        // Test largest algebraic
        let result_la = eigsh(&matrix, Some(1), Some("LA"), None).expect("Operation failed");
        assert!(!result_la.eigenvalues.is_empty());
        assert!(result_la.eigenvalues[0].is_finite());

        // Test smallest algebraic
        let result_sa = eigsh(&matrix, Some(1), Some("SA"), None).expect("Operation failed");
        assert!(!result_sa.eigenvalues.is_empty());
        assert!(result_sa.eigenvalues[0].is_finite());
    }

    #[test]
    fn test_eigsh_shift_invert() {
        // Create 2x2 symmetric matrix, lower triangular storage
        let data = vec![4.0, 1.0, 3.0]; // diagonal and lower elements
        let indptr = vec![0, 1, 3]; // row pointers
        let indices = vec![0, 0, 1]; // column indices
        let matrix = SymCsrMatrix::new(data, indptr, indices, (2, 2)).expect("Operation failed");

        let result =
            eigsh_shift_invert(&matrix, 2.0, Some(1), None, None).expect("Operation failed");

        // Check that we got results (convergence may vary)
        assert!(!result.eigenvalues.is_empty());
        assert!(result.eigenvalues[0].is_finite());
    }
}
