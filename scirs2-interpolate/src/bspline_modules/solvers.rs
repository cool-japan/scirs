//! Linear system solvers for B-spline computations
//!
//! This module contains optimized linear algebra routines specifically
//! designed for B-spline interpolation and least-squares fitting.

use scirs2_core::ndarray::{Array1, Array2, ArrayView1, ArrayView2};
use scirs2_core::numeric::{Float, FromPrimitive, Zero};
use std::fmt::{Debug, Display};
use std::ops::{Add, AddAssign, Div, DivAssign, Mul, MulAssign, RemAssign, Sub, SubAssign};

use crate::error::{InterpolateError, InterpolateResult};
use crate::numerical_stability_modules::dense::solve_any_scale;

/// Solve a linear system Ax = b using optimized structured matrix methods
///
/// This function automatically detects matrix structure and uses the most
/// appropriate solver (band, sparse, or dense).
pub fn solve_linear_system<T>(a: &ArrayView2<T>, b: &ArrayView1<T>) -> InterpolateResult<Array1<T>>
where
    T: Float
        + FromPrimitive
        + Debug
        + Display
        + Add<Output = T>
        + Sub<Output = T>
        + Mul<Output = T>
        + Div<Output = T>
        + Zero
        + AddAssign
        + SubAssign
        + MulAssign
        + DivAssign
        + RemAssign
        + Copy,
{
    if a.nrows() != a.ncols() {
        return Err(InterpolateError::invalid_input(
            "matrix must be square for direct solve".to_string(),
        ));
    }

    if a.nrows() != b.len() {
        return Err(InterpolateError::invalid_input(
            "matrix and vector dimensions must match".to_string(),
        ));
    }

    // Detect if matrix is banded (common for B-spline interpolation)
    let bandwidth = estimate_bandwidth(a);
    let n = a.nrows();

    // Use band solver if bandwidth is significantly smaller than matrix size
    if bandwidth > 0 && bandwidth < n / 4 {
        solve_band_system(a, b, bandwidth)
    } else {
        // Fall back to direct dense solver for small matrices or dense structure
        solve_dense_fallback(a, b)
    }
}

/// Solve a least-squares problem min ||Ax - b||^2 using optimized structured methods
///
/// This function uses structured matrix least squares solver which automatically
/// detects matrix structure for optimal performance.
pub fn solve_least_squares<T>(a: &ArrayView2<T>, b: &ArrayView1<T>) -> InterpolateResult<Array1<T>>
where
    T: Float
        + FromPrimitive
        + Debug
        + Display
        + Add<Output = T>
        + Sub<Output = T>
        + Mul<Output = T>
        + Div<Output = T>
        + Zero
        + AddAssign
        + SubAssign
        + MulAssign
        + DivAssign
        + RemAssign
        + Copy,
{
    if a.nrows() != b.len() {
        return Err(InterpolateError::invalid_input(
            "matrix and vector dimensions must match".to_string(),
        ));
    }

    // Use normal equations approach: solve (A^T A) x = A^T b
    let at = transpose_matrix(a);
    let ata = matrix_multiply(&at.view(), a)?;
    let atb = matrix_vector_multiply(&at.view(), b)?;

    // Add regularization for numerical stability
    let mut regularized_ata = ata.clone();
    let reg = if a.nrows() < a.ncols() {
        // Underdetermined system - add more regularization
        T::from_f64(1e-8).expect("Operation failed")
    } else {
        // Square or overdetermined system - add minimal regularization
        T::from_f64(1e-10).expect("Operation failed")
    };

    for i in 0..regularized_ata.nrows() {
        regularized_ata[[i, i]] += reg;
    }

    // Try to solve, if it fails, increase regularization
    match solve_linear_system(&regularized_ata.view(), &atb.view()) {
        Ok(result) => Ok(result),
        Err(_) => {
            // Increase regularization significantly
            for i in 0..regularized_ata.nrows() {
                regularized_ata[[i, i]] += T::from_f64(1e-6).expect("Operation failed");
            }
            solve_linear_system(&regularized_ata.view(), &atb.view())
        }
    }
}

/// Solve the banded system `A x = b` by LU factorisation with partial (row) pivoting.
///
/// `A` is square of order `n = bands.nrows()` with `kl` sub-diagonals and `ku`
/// super-diagonals.  `bands` has `2 kl + ku + 1` columns; entry `(i, j - i + kl)` holds
/// `A[i][j]` for `max(0, i - kl) <= j <= min(n - 1, i + ku)`, the remaining `kl` columns
/// are workspace for the fill-in that the row interchanges create (the layout of LAPACK's
/// `gbsv`, stored by rows).  The cost is `O(n (kl + ku) kl)`.
///
/// The elimination runs on the right-hand side as it is, so that every entry keeps its own
/// digits whatever the size of the others (ordinates of `1e-120` next to one of `1e200`).
/// Only when a sum of the elimination leaves the range — data next to the largest number of
/// the type — is the solve repeated in two parts, the large entries divided by a power of
/// two and the small ones as they are
/// ([`solve_any_scale`](crate::numerical_stability_modules::dense::solve_any_scale)).
///
/// An exactly zero (or non-finite) pivot, i.e. a singular matrix, and a system that has no
/// finite solution for a right-hand side of order one (singular to working precision) are
/// `NumericalInstability`; a solution component that lies outside the range of `T` is
/// `Overflow`.
pub(crate) fn solve_banded_partial_pivoting<T>(
    kl: usize,
    ku: usize,
    bands: Array2<T>,
    rhs: Array1<T>,
) -> InterpolateResult<Array1<T>>
where
    T: Float + Debug,
{
    let n = bands.nrows();
    let width = 2 * kl + ku + 1;
    if bands.ncols() != width || rhs.len() != n {
        return Err(InterpolateError::invalid_input(
            "banded system: storage and right-hand side do not match the matrix order".to_string(),
        ));
    }
    solve_any_scale(&rhs.view(), T::one(), "banded system", |b| {
        eliminate_banded(kl, ku, bands.clone(), b.to_owned())
    })
}

/// The elimination and back substitution of [`solve_banded_partial_pivoting`] for one
/// right-hand side, as it is: the result may contain values that are not finite.
pub(crate) fn eliminate_banded<T>(
    kl: usize,
    ku: usize,
    mut bands: Array2<T>,
    mut rhs: Array1<T>,
) -> InterpolateResult<Array1<T>>
where
    T: Float + Debug,
{
    let n = bands.nrows();
    // column j of row i lives at index j + kl - i
    for k in 0..n {
        let last_row = (k + kl).min(n - 1);
        let last_col = (k + kl + ku).min(n - 1);

        // pivot search in column k
        let mut pivot_row = k;
        let mut pivot_abs = bands[[k, kl]].abs();
        for i in (k + 1)..=last_row {
            let candidate = bands[[i, k + kl - i]].abs();
            if candidate > pivot_abs {
                pivot_abs = candidate;
                pivot_row = i;
            }
        }
        if pivot_abs == T::zero() {
            return Err(InterpolateError::NumericalInstability {
                message: format!("banded system is singular: zero pivot in column {k}"),
            });
        }
        if !pivot_abs.is_finite() {
            return Err(InterpolateError::NumericalInstability {
                message: format!(
                    "banded system: the pivot in column {k} is not finite (the matrix has \
                     non-finite entries or the elimination overflowed)"
                ),
            });
        }
        if pivot_row != k {
            for j in k..=last_col {
                let a = bands[[k, j + kl - k]];
                bands[[k, j + kl - k]] = bands[[pivot_row, j + kl - pivot_row]];
                bands[[pivot_row, j + kl - pivot_row]] = a;
            }
            rhs.swap(k, pivot_row);
        }

        let pivot = bands[[k, kl]];
        for i in (k + 1)..=last_row {
            let entry = bands[[i, k + kl - i]];
            if entry == T::zero() {
                continue;
            }
            let factor = entry / pivot;
            bands[[i, k + kl - i]] = T::zero();
            for j in (k + 1)..=last_col {
                let upper = bands[[k, j + kl - k]];
                bands[[i, j + kl - i]] = bands[[i, j + kl - i]] - factor * upper;
            }
            rhs[i] = rhs[i] - factor * rhs[k];
        }
    }

    // back substitution
    let mut x = Array1::<T>::zeros(n);
    for i in (0..n).rev() {
        let last_col = (i + kl + ku).min(n - 1);
        let mut sum = rhs[i];
        for j in (i + 1)..=last_col {
            sum = sum - bands[[i, j + kl - i]] * x[j];
        }
        let diagonal = bands[[i, kl]];
        if diagonal == T::zero() {
            return Err(InterpolateError::NumericalInstability {
                message: format!("banded system is singular: zero pivot in column {i}"),
            });
        }
        x[i] = sum / diagonal;
    }
    Ok(x)
}

/// Solve banded linear system using optimized band solver
fn solve_band_system<T>(
    a: &ArrayView2<T>,
    b: &ArrayView1<T>,
    bandwidth: usize,
) -> InterpolateResult<Array1<T>>
where
    T: Float
        + FromPrimitive
        + Debug
        + Add<Output = T>
        + Sub<Output = T>
        + Mul<Output = T>
        + Div<Output = T>
        + AddAssign
        + SubAssign
        + MulAssign
        + DivAssign
        + RemAssign
        + Zero
        + Copy,
{
    let _n = a.nrows();

    // For now, use a simplified band solver
    // In a full implementation, this would use optimized band LU decomposition

    // Convert to standard format and use dense solver
    // This is a placeholder - real band solver would be more efficient
    solve_dense_fallback(a, b)
}

/// Estimate the bandwidth of a matrix
///
/// Returns the maximum distance from the main diagonal that contains non-zero elements.
fn estimate_bandwidth<T: Float + Zero + FromPrimitive>(matrix: &ArrayView2<T>) -> usize {
    let n = matrix.nrows();
    let mut max_bandwidth = 0;
    let tolerance = T::from_f64(1e-14).expect("Operation failed");

    for i in 0..n {
        for j in 0..n {
            if matrix[[i, j]].abs() > tolerance {
                let bandwidth = i.abs_diff(j);
                max_bandwidth = max_bandwidth.max(bandwidth);
            }
        }
    }

    max_bandwidth
}

/// Dense fallback solver using Gaussian elimination
fn solve_dense_fallback<T>(
    matrix: &ArrayView2<T>,
    rhs: &ArrayView1<T>,
) -> InterpolateResult<Array1<T>>
where
    T: Float
        + FromPrimitive
        + Debug
        + Add<Output = T>
        + Sub<Output = T>
        + Mul<Output = T>
        + Div<Output = T>
        + AddAssign
        + SubAssign
        + MulAssign
        + DivAssign
        + RemAssign
        + Zero
        + Copy,
{
    let n = matrix.nrows();

    // Create augmented matrix [A|b]
    let mut aug = Array2::zeros((n, n + 1));
    for i in 0..n {
        for j in 0..n {
            aug[[i, j]] = matrix[[i, j]];
        }
        aug[[i, n]] = rhs[i];
    }

    // Forward elimination with partial pivoting
    for k in 0..n {
        // Find pivot
        let mut max_row = k;
        let mut max_val = aug[[k, k]].abs();
        for i in (k + 1)..n {
            let val = aug[[i, k]].abs();
            if val > max_val {
                max_val = val;
                max_row = i;
            }
        }

        // Check for singular matrix with more reasonable threshold
        // Use machine epsilon * matrix size as threshold for singularity
        let eps = T::from_f64(2.22e-16).expect("Operation failed"); // Machine epsilon for f64
        let threshold = eps
            * T::from_usize(n).expect("Operation failed")
            * T::from_f64(1e8).expect("Operation failed");
        if max_val < threshold {
            return Err(InterpolateError::NumericalInstability {
                message: "matrix is singular or nearly singular".to_string(),
            });
        }

        // Swap rows if needed
        if max_row != k {
            for j in 0..=n {
                let temp = aug[[k, j]];
                aug[[k, j]] = aug[[max_row, j]];
                aug[[max_row, j]] = temp;
            }
        }

        // Eliminate column k
        for i in (k + 1)..n {
            let factor = aug[[i, k]] / aug[[k, k]];
            for j in k..=n {
                let temp = aug[[k, j]];
                aug[[i, j]] -= factor * temp;
            }
        }
    }

    // Back substitution
    let mut x = Array1::zeros(n);
    for i in (0..n).rev() {
        let mut sum = aug[[i, n]];
        for j in (i + 1)..n {
            sum -= aug[[i, j]] * x[j];
        }
        x[i] = sum / aug[[i, i]];
    }

    Ok(x)
}

/// Transpose a matrix
pub fn transpose_matrix<T: Copy + Zero>(matrix: &ArrayView2<T>) -> Array2<T> {
    let (rows, cols) = matrix.dim();
    let mut result = Array2::<T>::zeros((cols, rows));

    for i in 0..rows {
        for j in 0..cols {
            result[[j, i]] = matrix[[i, j]];
        }
    }

    result
}

/// Multiply two matrices A * B
pub fn matrix_multiply<T>(a: &ArrayView2<T>, b: &ArrayView2<T>) -> InterpolateResult<Array2<T>>
where
    T: Float + Zero + AddAssign + MulAssign + Copy,
{
    if a.ncols() != b.nrows() {
        return Err(InterpolateError::invalid_input(
            "matrix dimensions do not match for multiplication".to_string(),
        ));
    }

    let (m, n) = (a.nrows(), b.ncols());
    let mut result = Array2::zeros((m, n));

    for i in 0..m {
        for j in 0..n {
            let mut sum = T::zero();
            for k in 0..a.ncols() {
                sum += a[[i, k]] * b[[k, j]];
            }
            result[[i, j]] = sum;
        }
    }

    Ok(result)
}

/// Multiply matrix A with vector b
pub fn matrix_vector_multiply<T>(
    a: &ArrayView2<T>,
    b: &ArrayView1<T>,
) -> InterpolateResult<Array1<T>>
where
    T: Float + Zero + AddAssign + Copy,
{
    if a.ncols() != b.len() {
        return Err(InterpolateError::invalid_input(
            "matrix and vector dimensions do not match for multiplication".to_string(),
        ));
    }

    let mut result = Array1::zeros(a.nrows());

    for i in 0..a.nrows() {
        let mut sum = T::zero();
        for j in 0..a.ncols() {
            sum += a[[i, j]] * b[j];
        }
        result[i] = sum;
    }

    Ok(result)
}

/// LU decomposition with partial pivoting
pub fn lu_decomposition<T>(
    matrix: &ArrayView2<T>,
) -> InterpolateResult<(Array2<T>, Array2<T>, Vec<usize>)>
where
    T: Float
        + FromPrimitive
        + Debug
        + Add<Output = T>
        + Sub<Output = T>
        + Mul<Output = T>
        + Div<Output = T>
        + AddAssign
        + SubAssign
        + MulAssign
        + DivAssign
        + Zero
        + Copy,
{
    let n = matrix.nrows();
    if n != matrix.ncols() {
        return Err(InterpolateError::invalid_input(
            "matrix must be square for LU decomposition".to_string(),
        ));
    }

    let mut l = Array2::zeros((n, n));
    let mut u = matrix.to_owned();
    let mut perm = Vec::new();

    // Initialize L as identity
    for i in 0..n {
        l[[i, i]] = T::one();
        perm.push(i);
    }

    // LU decomposition with partial pivoting
    for k in 0..n - 1 {
        // Find pivot
        let mut max_row = k;
        let mut max_val = u[[k, k]].abs();
        for i in (k + 1)..n {
            let val = u[[i, k]].abs();
            if val > max_val {
                max_val = val;
                max_row = i;
            }
        }

        // Check for singular matrix with more reasonable threshold
        // Use machine epsilon * matrix size as threshold for singularity
        let eps = T::from_f64(2.22e-16).expect("Operation failed"); // Machine epsilon for f64
        let threshold = eps
            * T::from_usize(n).expect("Operation failed")
            * T::from_f64(1000.0).expect("Operation failed");
        if max_val < threshold {
            return Err(InterpolateError::NumericalInstability {
                message: "matrix is singular or nearly singular".to_string(),
            });
        }

        // Swap rows in U and permutation
        if max_row != k {
            for j in 0..n {
                let temp = u[[k, j]];
                u[[k, j]] = u[[max_row, j]];
                u[[max_row, j]] = temp;
            }
            perm.swap(k, max_row);
        }

        // Elimination
        for i in (k + 1)..n {
            let factor = u[[i, k]] / u[[k, k]];
            l[[i, k]] = factor;

            for j in k..n {
                let kj_value = u[[k, j]];
                u[[i, j]] -= factor * kj_value;
            }
        }
    }

    Ok((l, u, perm))
}

/// Solve linear system using LU decomposition
pub fn solve_with_lu<T>(
    l: &ArrayView2<T>,
    u: &ArrayView2<T>,
    perm: &[usize],
    b: &ArrayView1<T>,
) -> InterpolateResult<Array1<T>>
where
    T: Float
        + FromPrimitive
        + Add<Output = T>
        + Sub<Output = T>
        + Mul<Output = T>
        + Div<Output = T>
        + AddAssign
        + SubAssign
        + Zero
        + Copy,
{
    let n = b.len();

    // Apply permutation to b
    let mut pb = Array1::zeros(n);
    for i in 0..n {
        pb[i] = b[perm[i]];
    }

    // Forward substitution: Ly = Pb
    let mut y = Array1::zeros(n);
    for i in 0..n {
        let mut sum = pb[i];
        for j in 0..i {
            sum -= l[[i, j]] * y[j];
        }
        y[i] = sum / l[[i, i]];
    }

    // Back substitution: Ux = y
    let mut x = Array1::zeros(n);
    for i in (0..n).rev() {
        let mut sum = y[i];
        for j in (i + 1)..n {
            sum -= u[[i, j]] * x[j];
        }
        x[i] = sum / u[[i, i]];
    }

    Ok(x)
}

/// Solve multiple right-hand sides efficiently using LU decomposition
pub fn solve_multiple_rhs<T>(
    matrix: &ArrayView2<T>,
    rhs_matrix: &ArrayView2<T>,
) -> InterpolateResult<Array2<T>>
where
    T: Float
        + FromPrimitive
        + Debug
        + Add<Output = T>
        + Sub<Output = T>
        + Mul<Output = T>
        + Div<Output = T>
        + AddAssign
        + SubAssign
        + MulAssign
        + DivAssign
        + Zero
        + Copy,
{
    if matrix.nrows() != rhs_matrix.nrows() {
        return Err(InterpolateError::invalid_input(
            "matrix and RHS dimensions must match".to_string(),
        ));
    }

    // Perform LU decomposition once
    let (l, u, perm) = lu_decomposition(matrix)?;

    let mut solutions = Array2::zeros((matrix.ncols(), rhs_matrix.ncols()));

    // Solve for each RHS column
    for j in 0..rhs_matrix.ncols() {
        let rhs_col = rhs_matrix.column(j);
        let solution = solve_with_lu(&l.view(), &u.view(), &perm, &rhs_col)?;

        for i in 0..solution.len() {
            solutions[[i, j]] = solution[i];
        }
    }

    Ok(solutions)
}

/// Compute matrix condition number (estimate)
pub fn condition_number<T>(matrix: &ArrayView2<T>) -> InterpolateResult<T>
where
    T: Float + FromPrimitive + Debug + Zero + Copy + AddAssign,
{
    let n = matrix.nrows();
    if n != matrix.ncols() {
        return Err(InterpolateError::invalid_input(
            "matrix must be square to compute condition number".to_string(),
        ));
    }

    // Simple estimate using matrix norms
    let matrix_norm = frobenius_norm(matrix);

    // Estimate of smallest singular value (simplified)
    let mut min_diag = T::infinity();
    for i in 0..n {
        let val = matrix[[i, i]].abs();
        if val < min_diag {
            min_diag = val;
        }
    }

    if min_diag < T::from_f64(1e-14).expect("Operation failed") {
        Ok(T::infinity())
    } else {
        Ok(matrix_norm / min_diag)
    }
}

/// Compute Frobenius norm of a matrix
fn frobenius_norm<T: Float + Zero + Copy + AddAssign>(matrix: &ArrayView2<T>) -> T {
    let mut sum = T::zero();
    for i in 0..matrix.nrows() {
        for j in 0..matrix.ncols() {
            let val = matrix[[i, j]];
            sum += val * val;
        }
    }
    sum.sqrt()
}

/// Solve the banded linear least-squares problem `min_c |A c - b|_2` by Givens rotations.
///
/// `A` has `n` columns and one row per observation; row `i` is non-zero only in the columns
/// `offsets[i] .. offsets[i] + width` and `values[(i, p)]` is the entry in column
/// `offsets[i] + p` (this is the shape of a weighted B-spline collocation matrix, `width = k + 1`).
/// The offsets must be non-decreasing (data sorted by abscissa).  The rows are rotated one at a
/// time into an upper triangular factor `R` of bandwidth `width` (the algorithm of Dierckx's
/// `fpback` / `fpgivs`; `O(m width^2)` operations, `O(n width)` memory), the same rotations
/// are applied to `b`, and `R c = Q^T b` is solved by back substitution.  The condition number of
/// the problem enters once (not squared as in the normal equations).
///
/// An error is returned when `R` is numerically singular: some diagonal entry satisfies
/// `|R_jj| <= max(m, n) u max_i |R_ii|` (`u` the unit roundoff), i.e. the columns of `A` are
/// linearly dependent to working precision (for B-splines: the Schoenberg-Whitney conditions are
/// violated or nearly so), or when the solution is not finite; a solution component outside
/// the range of `T` (after undoing the normalisation of `b` by a power of two) is `Overflow`.
pub(crate) fn solve_banded_least_squares_givens<T>(
    n: usize,
    offsets: &[usize],
    values: &Array2<T>,
    rhs: &[T],
) -> InterpolateResult<Array1<T>>
where
    T: Float + Debug,
{
    let m = offsets.len();
    let width = values.ncols();
    if values.nrows() != m || rhs.len() != m || width == 0 {
        return Err(InterpolateError::invalid_input(
            "banded least squares: inconsistent row storage".to_string(),
        ));
    }
    // the rotations run on the right-hand side as it is; the solve is repeated in two parts
    // only when a sum leaves the range (see `solve_banded_partial_pivoting`)
    solve_any_scale(
        &ArrayView1::from(rhs),
        T::one(),
        "banded least squares",
        |b| rotate_banded(n, offsets, values, b.as_slice().unwrap_or(&[])),
    )
}

/// The rotations and back substitution of [`solve_banded_least_squares_givens`] for one
/// right-hand side, as it is: the result may contain values that are not finite.
fn rotate_banded<T>(
    n: usize,
    offsets: &[usize],
    values: &Array2<T>,
    rhs: &[T],
) -> InterpolateResult<Array1<T>>
where
    T: Float + Debug,
{
    let m = offsets.len();
    let width = values.ncols();
    if rhs.len() != m {
        return Err(InterpolateError::invalid_input(
            "banded least squares: the right-hand side does not match the rows".to_string(),
        ));
    }
    let mut r = Array2::<T>::zeros((n, width));
    let mut z = Array1::<T>::zeros(n);
    let mut row = vec![T::zero(); width];

    for i in 0..m {
        let off = offsets[i];
        if off + width > n || (i > 0 && off < offsets[i - 1]) {
            return Err(InterpolateError::invalid_input(
                "banded least squares: row offsets out of range or not sorted".to_string(),
            ));
        }
        for p in 0..width {
            row[p] = values[[i, p]];
        }
        let mut b = rhs[i];
        for p in 0..width {
            let a = row[p];
            if a == T::zero() {
                continue;
            }
            let col = off + p;
            let d = r[[col, 0]].hypot(a);
            let c = r[[col, 0]] / d;
            let s = a / d;
            r[[col, 0]] = d;
            for q in 1..(width - p) {
                let rv = r[[col, q]];
                let xv = row[p + q];
                r[[col, q]] = c * rv + s * xv;
                row[p + q] = c * xv - s * rv;
            }
            let zv = z[col];
            z[col] = c * zv + s * b;
            b = c * b - s * zv;
        }
    }

    let mut max_diag = T::zero();
    for j in 0..n {
        let d = r[[j, 0]].abs();
        if d > max_diag {
            max_diag = d;
        }
    }
    let size = T::from(m.max(n)).ok_or_else(|| {
        InterpolateError::invalid_input(
            "banded least squares: problem size not representable".to_string(),
        )
    })?;
    let threshold = size * T::epsilon() * max_diag;
    for j in 0..n {
        let d = r[[j, 0]].abs();
        // written so that a NaN diagonal is rejected as well
        if d.is_nan() || d <= threshold {
            return Err(InterpolateError::NumericalInstability {
                message: format!(
                    "least-squares system is rank deficient: column {j} of the design matrix is \
                     (numerically) dependent on the others (|R_jj| = {:?}, largest |R_ii| = {:?}); \
                     the Schoenberg-Whitney conditions are violated or nearly so",
                    d, max_diag
                ),
            });
        }
    }

    let mut c = Array1::<T>::zeros(n);
    for j in (0..n).rev() {
        let mut sum = z[j];
        for q in 1..width.min(n - j) {
            sum = sum - r[[j, q]] * c[j + q];
        }
        c[j] = sum / r[[j, 0]];
    }
    Ok(c)
}

#[cfg(test)]
mod tests {
    use super::*;
    use scirs2_core::ndarray::array;

    #[test]
    fn test_dense_solver() {
        let a = array![[2.0, 1.0], [1.0, 3.0]];
        let b = array![1.0, 2.0];

        let x = solve_dense_fallback(&a.view(), &b.view()).expect("Operation failed");

        // Verify solution: Ax should equal b
        let verification = matrix_vector_multiply(&a.view(), &x.view()).expect("Operation failed");
        for i in 0..b.len() {
            assert!((verification[i] - b[i]).abs() < 1e-10);
        }
    }

    #[test]
    fn test_matrix_multiply() {
        let a = array![[1.0, 2.0], [3.0, 4.0]];
        let b = array![[5.0, 6.0], [7.0, 8.0]];

        let result = matrix_multiply(&a.view(), &b.view()).expect("Operation failed");

        // Expected: [[19, 22], [43, 50]]
        assert_eq!(result[[0, 0]], 19.0);
        assert_eq!(result[[0, 1]], 22.0);
        assert_eq!(result[[1, 0]], 43.0);
        assert_eq!(result[[1, 1]], 50.0);
    }

    #[test]
    fn test_lu_decomposition() {
        let a = array![[2.0, 1.0, 1.0], [1.0, 3.0, 2.0], [1.0, 0.0, 0.0]];

        let result = lu_decomposition(&a.view());
        assert!(result.is_ok());

        let (l, u, _perm) = result.expect("Operation failed");

        // L should be lower triangular with ones on diagonal
        for i in 0..l.nrows() {
            assert_eq!(l[[i, i]], 1.0);
            for j in (i + 1)..l.ncols() {
                assert_eq!(l[[i, j]], 0.0);
            }
        }

        // U should be upper triangular
        for i in 0..u.nrows() {
            for j in 0..i {
                assert!(u[[i, j]].abs() < 1e-10);
            }
        }
    }

    #[test]
    fn test_bandwidth_estimation() {
        // Tridiagonal matrix
        let mut a = Array2::zeros((4, 4));
        a[[0, 0]] = 1.0;
        a[[0, 1]] = 1.0;
        a[[1, 0]] = 1.0;
        a[[1, 1]] = 2.0;
        a[[1, 2]] = 1.0;
        a[[2, 1]] = 1.0;
        a[[2, 2]] = 2.0;
        a[[2, 3]] = 1.0;
        a[[3, 2]] = 1.0;
        a[[3, 3]] = 1.0;

        let bandwidth = estimate_bandwidth(&a.view());
        assert_eq!(bandwidth, 1); // Tridiagonal has bandwidth 1
    }

    #[test]
    fn test_banded_solver_pivots_and_detects_singularity() {
        // A = [[0, 1, 0], [2, 0, 1], [0, 3, 1]] (kl = ku = 1) needs row interchanges;
        // for x = [1, 2, 3] the right-hand side is [2, 5, 9].
        let mut bands = Array2::<f64>::zeros((3, 4));
        let entries = [
            (0usize, 0usize, 0.0),
            (0, 1, 1.0),
            (1, 0, 2.0),
            (1, 2, 1.0),
            (2, 1, 3.0),
            (2, 2, 1.0),
        ];
        for &(i, j, v) in &entries {
            bands[[i, j + 1 - i]] = v;
        }
        let rhs = Array1::from_vec(vec![2.0, 5.0, 9.0]);
        let x = solve_banded_partial_pivoting(1, 1, bands.clone(), rhs).expect("solve failed");
        for (got, want) in x.iter().zip([1.0, 2.0, 3.0]) {
            assert!((got - want).abs() < 1e-14, "got {got}, want {want}");
        }
        // a zero row is singular: an error, not a fallback
        let mut singular = Array2::<f64>::zeros((3, 4));
        singular[[0, 1]] = 1.0;
        singular[[2, 1]] = 1.0;
        let rhs = Array1::from_vec(vec![1.0, 1.0, 1.0]);
        // ... reported as a numerically singular system, not as invalid input
        assert!(matches!(
            solve_banded_partial_pivoting(1, 1, singular, rhs),
            Err(InterpolateError::NumericalInstability { .. })
        ));
    }

    #[test]
    fn test_rank_deficient_least_squares_is_numerical_instability() {
        // two identical rows [1, 1]: the columns are dependent (R_11 = 0)
        let offsets = [0usize, 0];
        let values = Array2::<f64>::from_elem((2, 2), 1.0);
        let rhs = [1.0, 2.0];
        assert!(matches!(
            solve_banded_least_squares_givens(2, &offsets, &values, &rhs),
            Err(InterpolateError::NumericalInstability { .. })
        ));
        // inconsistent row storage stays an argument error
        assert!(matches!(
            solve_banded_least_squares_givens(2, &offsets, &values, &[1.0]),
            Err(InterpolateError::InvalidInput { .. })
        ));
    }
}
