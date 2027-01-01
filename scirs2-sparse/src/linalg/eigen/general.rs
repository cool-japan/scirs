//! General eigenvalue solvers for sparse matrices
//!
//! This module provides eigenvalue solvers for general (non-symmetric) sparse matrices.

use super::lanczos::{EigenResult, LanczosOptions};
use super::restarted::{self, Eigenpairs, Request, Target};
use super::sparse_lu::{Pivoting, SparseLu};
use super::symmetric::{multiply, symmetric_pencil, Triplets};
use crate::error::{SparseError, SparseResult};
use crate::sparray::SparseArray;
use scirs2_core::ndarray::{Array1, Array2, Axis};
use scirs2_core::numeric::{Complex, Float};
use scirs2_core::SparseElement;
use std::collections::HashMap;
use std::fmt::Debug;
use std::ops::{Add, Div, Mul, Sub};

/// Find eigenvalues and eigenvectors of a general (non-symmetric) sparse matrix
///
/// This function computes eigenvalues of general sparse matrices using
/// iterative methods. For symmetric matrices, consider using the specialized
/// symmetric solvers which are more efficient.
///
/// # Arguments
///
/// * `matrix` - The sparse matrix (any SparseArray implementation)
/// * `k` - Number of eigenvalues to compute (optional, defaults to 6)
/// * `which` - Which eigenvalues to compute:
///   - "LM": Largest magnitude
///   - "SM": Smallest magnitude  
///   - "LR": Largest real part
///   - "SR": Smallest real part
///   - "LI": Largest imaginary part
///   - "SI": Smallest imaginary part
/// * `options` - Additional options for the solver
///
/// # Returns
///
/// Eigenvalue computation result with the requested eigenvalues and eigenvectors,
/// the eigenvalue that is wanted most first. `EigenResult` holds real numbers: if
/// one of the eigenvalues that were asked for is complex, the function returns an
/// error that says so, and [`eigs_complex`] gives the result.
///
/// # Examples
///
/// ```
/// use scirs2_sparse::linalg::eigs;
/// use scirs2_sparse::csr_array::CsrArray;
/// use scirs2_core::ndarray::Array1;
///
/// // Create a general sparse matrix
/// let data = Array1::from(vec![1.0, 2.0, 3.0, 4.0]);
/// let indices = Array1::from(vec![0, 1, 0, 1]);
/// let indptr = Array1::from(vec![0, 2, 4]);
/// let matrix = CsrArray::new(data, indices, indptr, (2, 2)).expect("Operation failed");
///
/// // Find the 2 largest eigenvalues in magnitude
/// let result = eigs(&matrix, Some(2), Some("LM"), None).expect("Operation failed");
/// ```
#[allow(dead_code)]
pub fn eigs<T, S>(
    matrix: &S,
    k: Option<usize>,
    which: Option<&str>,
    options: Option<LanczosOptions>,
) -> SparseResult<EigenResult<T>>
where
    T: Float
        + SparseElement
        + Debug
        + Copy
        + Add<Output = T>
        + Sub<Output = T>
        + Mul<Output = T>
        + Div<Output = T>
        + std::iter::Sum
        + scirs2_core::simd_ops::SimdUnifiedOps
        + Send
        + Sync
        + 'static
        + scirs2_core::ndarray::ScalarOperand,
    S: SparseArray<T>,
{
    let n = square_order(matrix)?;
    let opts = options.unwrap_or_default();
    let k = k.unwrap_or(6);
    let target = Target::parse(which.unwrap_or("LM"))?;
    let triplets = triplets(matrix);
    let imaginary = matches!(target, Target::LargestImaginary | Target::SmallestImaginary);
    if !imaginary && is_symmetric(&triplets) {
        return symmetric_pencil(&triplets, None, n, k, target, &opts);
    }
    general_eigen(&triplets, n, k, target, &opts)?.into_real()
}

/// Eigenvalues of a real matrix, which can be complex, with their eigenvectors.
#[derive(Debug, Clone)]
pub struct ComplexEigenResult<T> {
    /// The eigenvalues, the one that is wanted most first
    pub eigenvalues: Array1<Complex<T>>,
    /// Eigenvectors of norm one in the columns (if requested)
    pub eigenvectors: Option<Array2<Complex<T>>>,
    /// How often the operator was applied to a vector
    pub iterations: usize,
    /// `||A x - λ x||` for each eigenpair
    pub residuals: Array1<T>,
    /// Whether all of them have converged
    pub converged: bool,
}

/// Find eigenvalues and eigenvectors of a general sparse matrix, complex ones
/// included.
///
/// The arguments are those of [`eigs`]. "LR" and "SR" go by the real part, "LI"
/// and "SI" by the modulus of the imaginary part, "LM" and "SM" by the modulus.
/// Complex eigenvalues come in conjugate pairs, of which `k` can cut off one.
///
/// # Examples
///
/// ```
/// use scirs2_sparse::csr_array::CsrArray;
/// use scirs2_sparse::linalg::eigs_complex;
///
/// // A rotation by a right angle has the eigenvalues i and -i.
/// let a = CsrArray::from_triplets(&[0, 1], &[1, 0], &[-1.0, 1.0], (2, 2), false)?;
/// let result = eigs_complex(&a, Some(2), Some("LM"), None)?;
/// assert!((result.eigenvalues[0].im - 1.0_f64).abs() < 1e-12);
/// assert!((result.eigenvalues[1].im + 1.0_f64).abs() < 1e-12);
/// # Ok::<(), scirs2_sparse::error::SparseError>(())
/// ```
pub fn eigs_complex<T, S>(
    matrix: &S,
    k: Option<usize>,
    which: Option<&str>,
    options: Option<LanczosOptions>,
) -> SparseResult<ComplexEigenResult<T>>
where
    T: Float + SparseElement + Debug + Copy + 'static,
    S: SparseArray<T>,
{
    let n = square_order(matrix)?;
    general_eigen(
        &triplets(matrix),
        n,
        k.unwrap_or(6),
        Target::parse(which.unwrap_or("LM"))?,
        &options.unwrap_or_default(),
    )
}

/// The order of a square matrix.
pub(super) fn square_order<T, S>(matrix: &S) -> SparseResult<usize>
where
    T: Float + SparseElement + Debug + Copy + 'static,
    S: SparseArray<T>,
{
    let (n, m) = matrix.shape();
    if n != m {
        return Err(SparseError::ValueError(
            "Matrix must be square for eigenvalue computation".to_string(),
        ));
    }
    Ok(n)
}

pub(crate) fn triplets<T, S>(matrix: &S) -> Triplets<T>
where
    T: Float + SparseElement + Debug + Copy + 'static,
    S: SparseArray<T>,
{
    let (rows, cols, values) = matrix.find();
    rows.iter()
        .zip(&cols)
        .zip(&values)
        .map(|((&i, &j), &v)| (i, j, v))
        .collect()
}

/// Whether a matrix equals its transpose up to the rounding of a few operations.
fn is_symmetric<T: Float>(triplets: &Triplets<T>) -> bool {
    let mut elements: HashMap<(usize, usize), T> = HashMap::with_capacity(triplets.len());
    let mut largest = T::zero();
    for &(i, j, v) in triplets {
        let element = elements.entry((i, j)).or_insert_with(T::zero);
        *element = *element + v;
        largest = largest.max(v.abs());
    }
    let tolerance = T::from(4.0).unwrap_or_else(T::one) * T::epsilon() * largest;
    elements.iter().all(|(&(i, j), &v)| {
        let mirrored = elements.get(&(j, i)).copied().unwrap_or_else(T::zero);
        (v - mirrored).abs() <= tolerance
    })
}

fn general_eigen<T: Float + Debug + Copy>(
    a: &Triplets<T>,
    n: usize,
    k: usize,
    target: Target,
    options: &LanczosOptions,
) -> SparseResult<ComplexEigenResult<T>> {
    let request = Request {
        count: k.min(n),
        target,
        subspace: options.max_subspace_size.max(2 * k + 10),
        grow: true,
        max_restarts: options.max_iter,
        tolerance: T::from(options.tol).unwrap_or_else(T::epsilon),
    };
    let pairs = general_pairs(a, n, None, &request)?;
    ComplexEigenResult::from_pairs(a, pairs, options.compute_eigenvectors)
}

/// The Krylov-Schur method for `a`, or for its inverse if the eigenvalues of
/// the smallest modulus are wanted.
pub(crate) fn general_pairs<T: Float + Debug + Copy>(
    a: &Triplets<T>,
    n: usize,
    start: Option<&[T]>,
    request: &Request<T>,
) -> SparseResult<Eigenpairs<Complex<T>>> {
    if request.target != Target::SmallestMagnitude {
        return restarted::krylov_schur(n, &|x: &[T]| Ok(multiply(a, x)), start, request);
    }
    let largest = a.iter().fold(T::zero(), |m, &(_, _, v)| m.max(v.abs()));
    match general_shift_invert_pairs(a, n, T::zero(), start, request) {
        Err(SparseError::SingularMatrix(_)) if largest > T::zero() => {
            // Zero is an eigenvalue: see `symmetric_pairs`.
            let more = Request {
                count: (request.count + 2).min(n),
                ..*request
            };
            let sigma = T::epsilon().cbrt() * largest;
            let pairs = general_shift_invert_pairs(a, n, sigma, start, &more)?;
            let mut order = request.target.order(&pairs.values);
            order.truncate(request.count);
            Ok(pairs.select(&order))
        }
        other => other,
    }
}

/// The eigenvalues closest to `sigma`.
pub(crate) fn general_shift_invert_pairs<T: Float + Debug + Copy>(
    a: &Triplets<T>,
    n: usize,
    sigma: T,
    start: Option<&[T]>,
    request: &Request<T>,
) -> SparseResult<Eigenpairs<Complex<T>>> {
    let mut shifted = a.clone();
    shifted.extend((0..n).map(|i| (i, i, -sigma)));
    let lu = SparseLu::new(n, &shifted, Pivoting::Partial)?;
    let request = Request {
        target: Target::LargestMagnitude,
        ..*request
    };
    let mut pairs = restarted::krylov_schur(n, &|x: &[T]| Ok(lu.solve(x)), start, &request)?;
    for value in &mut pairs.values {
        *value = value.inv() + sigma;
    }
    // An inversion turns the order of a conjugate pair round.
    let mut order: Vec<usize> = (0..pairs.values.len()).collect();
    for k in 1..order.len() {
        let (x, y) = (pairs.values[order[k - 1]], pairs.values[order[k]]);
        if x.im < y.im && restarted::are_conjugate(x, y) {
            order.swap(k - 1, k);
        }
    }
    Ok(pairs.select(&order))
}

impl<T: Float + Debug + Copy> ComplexEigenResult<T> {
    pub(crate) fn from_pairs(
        a: &Triplets<T>,
        pairs: Eigenpairs<Complex<T>>,
        with_vectors: bool,
    ) -> SparseResult<Self> {
        let n = pairs.vectors.first().map_or(0, Vec::len);
        let zero = Complex::new(T::zero(), T::zero());
        let residuals = pairs
            .values
            .iter()
            .zip(&pairs.vectors)
            .map(|(&lambda, x)| {
                let mut r: Vec<Complex<T>> = x.iter().map(|&xi| -lambda * xi).collect();
                for &(i, j, v) in a {
                    r[i] = r[i] + x[j] * v;
                }
                r.iter().fold(T::zero(), |s, z| s + z.norm_sqr()).sqrt()
            })
            .collect();
        let eigenvectors = with_vectors.then(|| {
            let mut vectors = Array2::from_elem((n, pairs.vectors.len()), zero);
            for (k, x) in pairs.vectors.iter().enumerate() {
                // The phase is free; make the largest component real.
                let largest = x
                    .iter()
                    .fold(zero, |m, &z| if z.norm() > m.norm() { z } else { m });
                let phase = largest.conj() / largest.norm();
                for (i, &z) in x.iter().enumerate() {
                    vectors[[i, k]] = z * phase;
                }
            }
            vectors
        });
        Ok(Self {
            eigenvalues: Array1::from_vec(pairs.values),
            eigenvectors,
            iterations: pairs.applications,
            residuals,
            converged: pairs.converged,
        })
    }

    /// The result in real numbers; an error if an eigenvalue is not real.
    pub(crate) fn into_real(self) -> SparseResult<EigenResult<T>> {
        let largest = self
            .eigenvalues
            .iter()
            .fold(T::zero(), |m, z| m.max(z.norm()));
        // Rounding splits a real eigenvalue without a full set of eigenvectors
        // into a pair that is this far apart.
        let tolerance = T::from(8.0).unwrap_or_else(T::one) * T::epsilon().sqrt() * largest;
        if let Some(z) = self.eigenvalues.iter().find(|z| z.im.abs() > tolerance) {
            return Err(SparseError::ComputationError(format!(
                "The matrix has the complex eigenvalue {:?} {:+?}i; use eigs_complex",
                z.re, z.im
            )));
        }
        let eigenvectors = self.eigenvectors.map(|v| {
            let mut real = v.mapv(|z| z.re);
            for mut x in real.columns_mut() {
                let norm = x.iter().fold(T::zero(), |s, &v| s + v * v).sqrt();
                x.mapv_inplace(|v| v / norm);
            }
            real
        });
        Ok(EigenResult {
            eigenvalues: self.eigenvalues.mapv(|z| z.re),
            eigenvectors,
            iterations: self.iterations,
            residuals: self.residuals,
            converged: self.converged,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::csr_array::CsrArray;

    #[test]
    fn test_eigs_basic() {
        // Create a simple 2x2 matrix
        // CSR format: data and indices must have same length
        let data = vec![2.0, 1.0, 1.0]; // 3 non-zero elements
        let indices = vec![0, 1, 1]; // Column indices for each element
        let indptr = vec![0, 2, 3]; // Row pointers: row 0 has 2 elements, row 1 has 1 element
        let matrix = CsrArray::new(data.into(), indices.into(), indptr.into(), (2, 2))
            .expect("Operation failed");

        let result = eigs(&matrix, Some(1), Some("LM"), None).expect("Operation failed");
        assert!(result.converged);
        assert!((result.eigenvalues[0] - 2.0).abs() < 1e-14);
        let x = result.eigenvectors.expect("eigenvectors");
        assert!((x[[0, 0]].abs() - 1.0).abs() < 1e-14 && x[[1, 0]].abs() < 1e-14);
    }

    #[test]
    fn test_is_symmetric() {
        // Create a symmetric matrix
        let data = vec![2.0, 1.0, 1.0, 2.0];
        let indices = vec![0, 1, 0, 1];
        let indptr = vec![0, 2, 4];
        let matrix = CsrArray::new(data.into(), indices.into(), indptr.into(), (2, 2))
            .expect("Operation failed");

        let is_sym = is_symmetric(&triplets(&matrix));
        assert!(is_sym);
    }
}
