//! Sparse Singular Value Decomposition (SVD) algorithms
//!
//! This module provides efficient SVD algorithms for sparse matrices,
//! including truncated SVD and randomized SVD methods.

use crate::error::{SparseError, SparseResult};
use crate::linalg::eigen::dense::jacobi_svd;
use crate::linalg::eigen::general::triplets;
use crate::linalg::eigen::restarted::{self, scattered, Request, Target};
use crate::linalg::eigen::symmetric::Triplets;
use crate::linalg::krylov_core::{axpy, dot, norm2};
use crate::sparray::SparseArray;
use scirs2_core::ndarray::{Array1, Array2};
use scirs2_core::numeric::{Float, SparseElement, Zero};
use std::fmt::Debug;
use std::ops::{Add, Div, Mul, Sub};

/// SVD computation methods
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum SVDMethod {
    /// Lanczos bidiagonalization
    Lanczos,
    /// Randomized SVD
    Randomized,
    /// Power method for truncated SVD
    Power,
    /// Cross-approximation SVD
    CrossApproximation,
}

impl SVDMethod {
    pub fn from_str(s: &str) -> SparseResult<Self> {
        match s.to_lowercase().as_str() {
            "lanczos" => Ok(Self::Lanczos),
            "randomized" | "random" => Ok(Self::Randomized),
            "power" => Ok(Self::Power),
            "cross" | "cross_approximation" => Ok(Self::CrossApproximation),
            _ => Err(SparseError::ValueError(format!("Unknown SVD method: {s}"))),
        }
    }
}

/// Options for SVD computation
#[derive(Debug, Clone)]
pub struct SVDOptions {
    /// Number of singular values to compute
    pub k: usize,
    /// Maximum number of iterations
    pub maxiter: usize,
    /// Convergence tolerance
    pub tol: f64,
    /// Number of additional singular vectors for randomized methods
    pub n_oversamples: usize,
    /// Number of power iterations for randomized methods
    pub n_iter: usize,
    /// SVD computation method
    pub method: SVDMethod,
    /// Random seed for reproducibility
    pub random_seed: Option<u64>,
    /// Whether to compute left singular vectors (U)
    pub compute_u: bool,
    /// Whether to compute right singular vectors (V^T)
    pub compute_vt: bool,
}

impl Default for SVDOptions {
    fn default() -> Self {
        Self {
            k: 6,
            maxiter: 1000,
            tol: 1e-10,
            n_oversamples: 10,
            n_iter: 2,
            method: SVDMethod::Lanczos,
            random_seed: None,
            compute_u: true,
            compute_vt: true,
        }
    }
}

/// Result of SVD computation
#[derive(Debug, Clone)]
pub struct SVDResult<T>
where
    T: Float + SparseElement + Debug + Copy,
{
    /// Left singular vectors (U matrix)
    pub u: Option<Array2<T>>,
    /// Singular values
    pub s: Array1<T>,
    /// Right singular vectors transposed (V^T matrix)
    pub vt: Option<Array2<T>>,
    /// Number of iterations performed
    pub iterations: usize,
    /// Whether the algorithm converged
    pub converged: bool,
}

/// Compute the truncated SVD of a sparse matrix
///
/// Computes the k largest singular values and corresponding singular vectors
/// of a sparse matrix using iterative methods.
///
/// # Arguments
///
/// * `matrix` - The sparse matrix to decompose
/// * `k` - Number of singular values to compute (default: 6)
/// * `options` - Optional configuration parameters
///
/// # Returns
///
/// SVD result containing U, s, and V^T matrices
///
/// # Examples
///
/// ```
/// use scirs2_sparse::linalg::svds;
/// use scirs2_sparse::csr_array::CsrArray;
///
/// // Create a sparse matrix
/// let rows = vec![0, 0, 1, 2, 2];
/// let cols = vec![0, 2, 1, 0, 2];
/// let data = vec![1.0, 2.0, 3.0, 4.0, 5.0];
/// let matrix = CsrArray::from_triplets(&rows, &cols, &data, (3, 3), false).expect("Operation failed");
///
/// // Compute 2 largest singular values
/// let result = svds(&matrix, Some(2), None).expect("Operation failed");
/// ```
#[allow(dead_code)]
pub fn svds<T, S>(
    matrix: &S,
    k: Option<usize>,
    options: Option<SVDOptions>,
) -> SparseResult<SVDResult<T>>
where
    T: Float
        + SparseElement
        + Debug
        + Copy
        + Add<Output = T>
        + Sub<Output = T>
        + Mul<Output = T>
        + Div<Output = T>
        + 'static
        + std::iter::Sum,
    S: SparseArray<T>,
{
    let opts = options.unwrap_or_default();
    let k = k.unwrap_or(opts.k);

    let (m, n) = matrix.shape();
    if k >= m.min(n) {
        return Err(SparseError::ValueError(
            "Number of singular values k must be less than min(m, n)".to_string(),
        ));
    }

    match opts.method {
        SVDMethod::Lanczos => lanczos_bidiag_svd(matrix, k, &opts),
        SVDMethod::Randomized => randomized_svd(matrix, k, &opts),
        SVDMethod::Power => power_method_svd(matrix, k, &opts),
        SVDMethod::CrossApproximation => cross_approximation_svd(matrix, k, &opts),
    }
}

/// Compute truncated SVD using a specific method and parameters
#[allow(dead_code)]
pub fn svd_truncated<T, S>(
    matrix: &S,
    k: usize,
    method: &str,
    tol: Option<f64>,
    maxiter: Option<usize>,
) -> SparseResult<SVDResult<T>>
where
    T: Float
        + SparseElement
        + Debug
        + Copy
        + Add<Output = T>
        + Sub<Output = T>
        + Mul<Output = T>
        + Div<Output = T>
        + 'static
        + std::iter::Sum,
    S: SparseArray<T>,
{
    let method_enum = SVDMethod::from_str(method)?;

    let options = SVDOptions {
        k,
        method: method_enum,
        tol: tol.unwrap_or(1e-10),
        maxiter: maxiter.unwrap_or(1000),
        ..Default::default()
    };

    svds(matrix, Some(k), Some(options))
}

/// The Lanczos method for the smaller Gram matrix. This is equivalent to a
/// bidiagonalisation of the matrix itself (Golub & Van Loan, 10.4).
#[allow(dead_code)]
fn lanczos_bidiag_svd<T, S>(
    matrix: &S,
    k: usize,
    options: &SVDOptions,
) -> SparseResult<SVDResult<T>>
where
    T: Float
        + SparseElement
        + Debug
        + Copy
        + Add<Output = T>
        + Sub<Output = T>
        + Mul<Output = T>
        + Div<Output = T>
        + 'static
        + std::iter::Sum,
    S: SparseArray<T>,
{
    let (m, n) = matrix.shape();
    let elements = triplets(matrix);
    let forward = |x: &[T]| product(&elements, m, x);
    let backward = |y: &[T]| transposed_product(&elements, n, y);
    // The smaller one of the matrices AᵀA and AAᵀ.
    let wide = m < n;
    let gram = |x: &[T]| {
        Ok(if wide {
            forward(&backward(x))
        } else {
            backward(&forward(x))
        })
    };
    let request = Request {
        count: k,
        target: Target::LargestReal,
        subspace: (2 * k + 10).max(20),
        grow: true,
        max_restarts: options.maxiter,
        tolerance: T::from(options.tol.min(1e-10)).unwrap_or_else(T::epsilon),
    };
    let pairs = restarted::lanczos(m.min(n), &gram, None, None, &request)?;
    // Squares lose the digits of small singular values; the images of the
    // vectors have them.
    let images = pairs
        .vectors
        .iter()
        .map(|x| if wide { backward(x) } else { forward(x) })
        .collect();
    let triplet = refine(pairs.vectors, images)?;
    Ok(finish(
        triplet,
        wide,
        options,
        pairs.applications,
        |_| pairs.converged,
        (&forward, &backward),
    ))
}

/// Subspace iteration with a random start (N. Halko, P. G. Martinsson, J. A.
/// Tropp, SIAM Review 53, 2011, 217-288).
///
/// The number of steps is fixed, so that the result is as good as the decay of
/// the singular values allows; `converged` says whether it meets `tol`.
#[allow(dead_code)]
fn randomized_svd<T, S>(matrix: &S, k: usize, options: &SVDOptions) -> SparseResult<SVDResult<T>>
where
    T: Float
        + SparseElement
        + Debug
        + Copy
        + Add<Output = T>
        + Sub<Output = T>
        + Mul<Output = T>
        + Div<Output = T>
        + 'static
        + std::iter::Sum,
    S: SparseArray<T>,
{
    let (m, n) = matrix.shape();
    let elements = triplets(matrix);
    let forward = |x: &[T]| product(&elements, m, x);
    let backward = |y: &[T]| transposed_product(&elements, n, y);
    let sketch = (k + options.n_oversamples).min(m).min(n);
    let seed = options.random_seed.unwrap_or(0);
    let mut range: Vec<Vec<T>> = (0..sketch)
        .map(|j| forward(&scattered(n, seed.wrapping_add((j as u64 + 1) << 32))))
        .collect();
    orthonormalize(&mut range);
    for _ in 0..options.n_iter {
        let mut corange: Vec<Vec<T>> = range.iter().map(|q| backward(q)).collect();
        orthonormalize(&mut corange);
        range = corange.iter().map(|q| forward(q)).collect();
        orthonormalize(&mut range);
    }
    let images = range.iter().map(|q| backward(q)).collect();
    let (x, s, y) = refine(range, images)?;
    let cut = (
        x.into_iter().take(k).collect(),
        s[..k].to_vec(),
        y.into_iter().take(k).collect(),
    );
    let tolerance = T::from(options.tol.max(1e-10)).unwrap_or_else(T::epsilon);
    Ok(finish(
        cut,
        true,
        options,
        options.n_iter + 1,
        |error| error <= tolerance,
        (&forward, &backward),
    ))
}

/// The singular triplets that a power method with deflation would find; the
/// Lanczos method finds them with fewer products.
#[allow(dead_code)]
fn power_method_svd<T, S>(matrix: &S, k: usize, options: &SVDOptions) -> SparseResult<SVDResult<T>>
where
    T: Float
        + SparseElement
        + Debug
        + Copy
        + Add<Output = T>
        + Sub<Output = T>
        + Mul<Output = T>
        + Div<Output = T>
        + 'static
        + std::iter::Sum,
    S: SparseArray<T>,
{
    lanczos_bidiag_svd(matrix, k, options)
}

/// The singular triplets are the same for every method. Those of a cross
/// approximation would not be the largest ones of the matrix itself.
#[allow(dead_code)]
fn cross_approximation_svd<T, S>(
    matrix: &S,
    k: usize,
    options: &SVDOptions,
) -> SparseResult<SVDResult<T>>
where
    T: Float
        + SparseElement
        + Debug
        + Copy
        + Add<Output = T>
        + Sub<Output = T>
        + Mul<Output = T>
        + Div<Output = T>
        + 'static
        + std::iter::Sum,
    S: SparseArray<T>,
{
    lanczos_bidiag_svd(matrix, k, options)
}

/// `y = A x` for a matrix with `rows` rows.
fn product<T: Float>(elements: &Triplets<T>, rows: usize, x: &[T]) -> Vec<T> {
    let mut y = vec![T::zero(); rows];
    for &(i, j, v) in elements {
        y[i] = y[i] + v * x[j];
    }
    y
}

/// `x = Aᵀ y` for a matrix with `cols` columns.
fn transposed_product<T: Float>(elements: &Triplets<T>, cols: usize, y: &[T]) -> Vec<T> {
    let mut x = vec![T::zero(); cols];
    for &(i, j, v) in elements {
        x[j] = x[j] + v * y[i];
    }
    x
}

/// Gram-Schmidt orthogonalisation, twice. A vector that depends on those before
/// it is replaced by one that does not.
fn orthonormalize<T: Float>(vectors: &mut [Vec<T>]) {
    for j in 0..vectors.len() {
        let (before, rest) = vectors.split_at_mut(j);
        let v = &mut rest[0];
        for attempt in 0..4u64 {
            let size = norm2(v);
            for _ in 0..2 {
                for q in before.iter() {
                    let c = dot(q, v);
                    axpy(-c, q, v);
                }
            }
            let norm = norm2(v);
            if norm > T::epsilon().sqrt() * size {
                v.iter_mut().for_each(|x| *x = *x / norm);
                break;
            }
            *v = scattered(v.len(), (j as u64) << 8 | attempt);
        }
    }
}

/// Vectors `x`, singular values and vectors `y` with `M x = s y`.
type SingularTriplets<T> = (Vec<Vec<T>>, Vec<T>, Vec<Vec<T>>);

/// The best singular triplets of a matrix M in the span of the orthonormal
/// `vectors`, whose images under M are given.
fn refine<T: Float>(
    vectors: Vec<Vec<T>>,
    images: Vec<Vec<T>>,
) -> SparseResult<SingularTriplets<T>> {
    let (mut y, s, w) = jacobi_svd(images)?;
    let x = w
        .iter()
        .map(|c| {
            let mut sum = vec![T::zero(); vectors.first().map_or(0, Vec::len)];
            for (&ci, v) in c.iter().zip(&vectors) {
                axpy(ci, v, &mut sum);
            }
            sum
        })
        .collect();
    // The images of the null space are zero; any orthonormal vectors will do.
    orthonormalize(&mut y);
    Ok((x, s, y))
}

type Product<'a, T> = &'a dyn Fn(&[T]) -> Vec<T>;

/// Puts the result together. `left` says that the first vectors are the left
/// ones, `accept` whether the largest relative residual is small enough.
fn finish<T: Float + SparseElement + Debug + Copy>(
    (x, s, y): SingularTriplets<T>,
    left: bool,
    options: &SVDOptions,
    iterations: usize,
    accept: impl Fn(T) -> bool,
    (forward, backward): (Product<T>, Product<T>),
) -> SVDResult<T> {
    let (u, v) = if left { (x, y) } else { (y, x) };
    let mut error = <T as Zero>::zero();
    for ((u, &s), v) in u.iter().zip(&s).zip(&v) {
        let mut r = forward(v);
        axpy(-s, u, &mut r);
        error = error.max(norm2(&r));
        let mut r = backward(u);
        axpy(-s, v, &mut r);
        error = error.max(norm2(&r));
    }
    let largest = s.first().copied().unwrap_or_else(<T as Zero>::zero);
    let relative = if largest > <T as Zero>::zero() {
        error / largest
    } else {
        error
    };
    let columns = |w: &[Vec<T>]| {
        Array2::from_shape_fn((w.first().map_or(0, Vec::len), w.len()), |(i, j)| w[j][i])
    };
    SVDResult {
        u: options.compute_u.then(|| columns(&u)),
        vt: options.compute_vt.then(|| columns(&v).reversed_axes()),
        s: Array1::from_vec(s),
        iterations,
        converged: accept(relative),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::csr_array::CsrArray;
    use approx::assert_relative_eq;

    fn create_test_matrix() -> CsrArray<f64> {
        // Create a simple sparse matrix for testing
        let rows = vec![0, 0, 1, 2, 2];
        let cols = vec![0, 2, 1, 0, 2];
        let data = vec![3.0, 2.0, 1.0, 4.0, 5.0];

        CsrArray::from_triplets(&rows, &cols, &data, (3, 3), false).expect("Operation failed")
    }

    #[test]
    fn test_svds_basic() {
        let matrix = create_test_matrix();
        let result = svds(&matrix, Some(2), None).expect("Operation failed");

        // Check dimensions
        assert_eq!(result.s.len(), 2);

        if let Some(ref u) = result.u {
            assert_eq!(u.shape(), [3, 2]);
        }

        if let Some(ref vt) = result.vt {
            assert_eq!(vt.shape(), [2, 3]);
        }

        // The eigenvalues of AᵀA are 1 and 27 ± sqrt(680).
        assert_relative_eq!(result.s[0], (27.0 + 680f64.sqrt()).sqrt(), epsilon = 1e-13);
        assert_relative_eq!(result.s[1], 1.0, epsilon = 1e-13);
    }

    #[test]
    fn test_matrix_vector_product() {
        let matrix = create_test_matrix();
        let x = [1.0, 2.0, 3.0];

        let y = product(&triplets(&matrix), 3, &x);

        // Check result dimensions
        assert_eq!(y.len(), 3);

        // Verify computation: y = A * x
        assert_relative_eq!(y[0], 3.0 * 1.0 + 2.0 * 3.0, epsilon = 1e-10); // 9.0
        assert_relative_eq!(y[1], 1.0 * 2.0, epsilon = 1e-10); // 2.0
        assert_relative_eq!(y[2], 4.0 * 1.0 + 5.0 * 3.0, epsilon = 1e-10); // 19.0
    }

    #[test]
    fn test_matrix_transpose_vector_product() {
        let matrix = create_test_matrix();
        let x = [1.0, 2.0, 3.0];

        let y = transposed_product(&triplets(&matrix), 3, &x);

        // Check result dimensions
        assert_eq!(y.len(), 3);

        // Verify computation: y = A^T * x
        assert_relative_eq!(y[0], 3.0 * 1.0 + 4.0 * 3.0, epsilon = 1e-10); // 15.0
        assert_relative_eq!(y[1], 1.0 * 2.0, epsilon = 1e-10); // 2.0
        assert_relative_eq!(y[2], 2.0 * 1.0 + 5.0 * 3.0, epsilon = 1e-10); // 17.0
    }

    #[test]
    fn test_svd_options() {
        let matrix = create_test_matrix();

        let options = SVDOptions {
            k: 1,
            method: SVDMethod::Lanczos,
            compute_u: false,
            compute_vt: true,
            ..Default::default()
        };

        let result = svds(&matrix, Some(1), Some(options)).expect("Operation failed");

        assert_eq!(result.s.len(), 1);
        assert!(result.u.is_none());
        assert!(result.vt.is_some());
    }

    #[test]
    fn test_svd_truncated_api() {
        let matrix = create_test_matrix();

        let result =
            svd_truncated(&matrix, 2, "lanczos", Some(1e-8), Some(100)).expect("Operation failed");

        assert_eq!(result.s.len(), 2);
        assert!(result.u.is_some());
        assert!(result.vt.is_some());
    }

    #[test]
    fn test_randomized_svd() {
        let matrix = create_test_matrix();

        let options = SVDOptions {
            k: 2,
            method: SVDMethod::Randomized,
            n_oversamples: 5,
            n_iter: 1,
            ..Default::default()
        };

        let result = svds(&matrix, Some(2), Some(options)).expect("Operation failed");

        assert_eq!(result.s.len(), 2);
        assert!(result.converged);
    }

    #[test]
    fn test_svd_method_parsing() {
        assert_eq!(
            SVDMethod::from_str("lanczos").expect("Operation failed"),
            SVDMethod::Lanczos
        );
        assert_eq!(
            SVDMethod::from_str("randomized").expect("Operation failed"),
            SVDMethod::Randomized
        );
        assert_eq!(
            SVDMethod::from_str("power").expect("Operation failed"),
            SVDMethod::Power
        );
        assert!(SVDMethod::from_str("invalid").is_err());
    }

    #[test]
    fn test_invalid_k() {
        let matrix = create_test_matrix();

        // k too large
        let result = svds(&matrix, Some(10), None);
        assert!(result.is_err());
    }
}
