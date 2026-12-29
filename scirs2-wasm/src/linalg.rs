//! Linear algebra operations for WASM

use crate::array::WasmArray;
use crate::error::WasmError;
use scirs2_core::ndarray::Array2;
use serde::Serialize;
use wasm_bindgen::prelude::*;

/// Compute the determinant of a square matrix
#[wasm_bindgen]
pub fn det(arr: &WasmArray) -> Result<f64, JsValue> {
    if arr.ndim() != 2 {
        return Err(
            WasmError::InvalidDimensions("Determinant requires a 2D matrix".to_string()).into(),
        );
    }

    let matrix = arr
        .data()
        .clone()
        .into_dimensionality::<ndarray::Ix2>()
        .map_err(|e: ndarray::ShapeError| WasmError::ComputationError(e.to_string()))?;

    if matrix.nrows() != matrix.ncols() {
        return Err(WasmError::InvalidDimensions(
            "Determinant requires a square matrix".to_string(),
        )
        .into());
    }

    // Simple implementation for small matrices
    match matrix.nrows() {
        1 => Ok(matrix[[0, 0]]),
        2 => Ok(matrix[[0, 0]] * matrix[[1, 1]] - matrix[[0, 1]] * matrix[[1, 0]]),
        _ => {
            // For larger matrices, use a more sophisticated algorithm
            // This is a simplified LU decomposition-based approach
            Ok(compute_det_lu(&matrix))
        }
    }
}

/// Compute matrix inverse
#[wasm_bindgen]
pub fn inv(arr: &WasmArray) -> Result<WasmArray, JsValue> {
    if arr.ndim() != 2 {
        return Err(
            WasmError::InvalidDimensions("Inverse requires a 2D matrix".to_string()).into(),
        );
    }

    let matrix = arr
        .data()
        .clone()
        .into_dimensionality::<ndarray::Ix2>()
        .map_err(|e: ndarray::ShapeError| WasmError::ComputationError(e.to_string()))?;

    if matrix.nrows() != matrix.ncols() {
        return Err(
            WasmError::InvalidDimensions("Inverse requires a square matrix".to_string()).into(),
        );
    }

    let inv_matrix = compute_inverse_gauss_jordan(&matrix).map_err(WasmError::ComputationError)?;

    Ok(WasmArray::from_array(inv_matrix.into_dyn()))
}

/// Compute the trace of a matrix (sum of diagonal elements)
#[wasm_bindgen]
pub fn trace(arr: &WasmArray) -> Result<f64, JsValue> {
    if arr.ndim() != 2 {
        return Err(WasmError::InvalidDimensions("Trace requires a 2D matrix".to_string()).into());
    }

    let matrix = arr
        .data()
        .clone()
        .into_dimensionality::<ndarray::Ix2>()
        .map_err(|e: ndarray::ShapeError| WasmError::ComputationError(e.to_string()))?;

    if matrix.nrows() != matrix.ncols() {
        return Err(
            WasmError::InvalidDimensions("Trace requires a square matrix".to_string()).into(),
        );
    }

    let mut sum = 0.0;
    for i in 0..matrix.nrows() {
        sum += matrix[[i, i]];
    }

    Ok(sum)
}

/// Compute the matrix rank: the number of singular values above `tolerance`
///
/// Without a tolerance, singular values count if they are above the rounding errors of the
/// largest one, `max(rows, cols) * EPSILON * largest`, as in NumPy.
#[wasm_bindgen]
pub fn rank(arr: &WasmArray, tolerance: Option<f64>) -> Result<usize, JsValue> {
    if arr.ndim() != 2 {
        return Err(WasmError::InvalidDimensions("Rank requires a 2D matrix".to_string()).into());
    }

    let matrix = arr
        .data()
        .clone()
        .into_dimensionality::<ndarray::Ix2>()
        .map_err(|e: ndarray::ShapeError| WasmError::ComputationError(e.to_string()))?;

    if matrix.iter().any(|x| !x.is_finite()) {
        return Err(WasmError::InvalidParameter(
            "Rank of a matrix with non-finite values".to_string(),
        )
        .into());
    }

    Ok(compute_rank(&matrix, tolerance).map_err(WasmError::ComputationError)?)
}

/// Compute the Frobenius norm of a matrix
#[wasm_bindgen]
pub fn norm_frobenius(arr: &WasmArray) -> f64 {
    arr.data().iter().map(|&x| x * x).sum::<f64>().sqrt()
}

/// Solve a system of linear equations Ax = b
#[wasm_bindgen]
pub fn solve(a: &WasmArray, b: &WasmArray) -> Result<WasmArray, JsValue> {
    if a.ndim() != 2 || b.ndim() != 1 {
        return Err(WasmError::InvalidDimensions(
            "solve requires A to be 2D and b to be 1D".to_string(),
        )
        .into());
    }

    let matrix_a = a
        .data()
        .clone()
        .into_dimensionality::<ndarray::Ix2>()
        .map_err(|e: ndarray::ShapeError| WasmError::ComputationError(e.to_string()))?;
    let vector_b = b
        .data()
        .clone()
        .into_dimensionality::<ndarray::Ix1>()
        .map_err(|e: ndarray::ShapeError| WasmError::ComputationError(e.to_string()))?;

    if matrix_a.nrows() != matrix_a.ncols() {
        return Err(WasmError::InvalidDimensions("A must be a square matrix".to_string()).into());
    }

    if matrix_a.nrows() != vector_b.len() {
        return Err(WasmError::ShapeMismatch {
            expected: vec![matrix_a.nrows()],
            actual: vec![vector_b.len()],
        }
        .into());
    }

    // Use Gaussian elimination with partial pivoting
    let solution =
        solve_linear_system(&matrix_a, &vector_b).map_err(WasmError::ComputationError)?;

    Ok(WasmArray::from_array(solution.into_dyn()))
}

// Helper functions

fn compute_det_lu(matrix: &Array2<f64>) -> f64 {
    let n = matrix.nrows();
    let mut lu = matrix.clone();
    let mut sign = 1.0;

    // LU decomposition with partial pivoting
    for k in 0..n {
        // Find pivot
        let mut max_val = lu[[k, k]].abs();
        let mut max_row = k;

        for i in (k + 1)..n {
            let val = lu[[i, k]].abs();
            if val > max_val {
                max_val = val;
                max_row = i;
            }
        }

        if max_val == 0.0 {
            return 0.0; // Matrix is singular
        }

        // Swap rows if needed
        if max_row != k {
            for j in 0..n {
                let temp = lu[[k, j]];
                lu[[k, j]] = lu[[max_row, j]];
                lu[[max_row, j]] = temp;
            }
            sign = -sign;
        }

        // Eliminate
        for i in (k + 1)..n {
            let factor = lu[[i, k]] / lu[[k, k]];
            for j in k..n {
                lu[[i, j]] -= factor * lu[[k, j]];
            }
        }
    }

    // Compute determinant as product of diagonal elements
    let mut det = sign;
    for i in 0..n {
        det *= lu[[i, i]];
    }

    det
}

fn compute_inverse_gauss_jordan(matrix: &Array2<f64>) -> Result<Array2<f64>, String> {
    let n = matrix.nrows();
    let elements: Vec<f64> = matrix.iter().copied().collect();
    let inverse = scirs2_core::numeric::small_matrix::inverse(n, &elements)
        .ok_or_else(|| "Matrix is singular or near-singular".to_string())?;
    Array2::from_shape_vec((n, n), inverse).map_err(|e| e.to_string())
}

/// Number of singular values above `tolerance`, whose default is NumPy's
fn compute_rank(matrix: &Array2<f64>, tolerance: Option<f64>) -> Result<usize, String> {
    if matrix.is_empty() {
        return Ok(0);
    }
    let values = jacobi_svd(matrix)?.singular_values;
    let size = matrix.nrows().max(matrix.ncols()) as f64;
    let tolerance = tolerance.unwrap_or(values[0] * size * f64::EPSILON);
    Ok(values.iter().filter(|value| **value > tolerance).count())
}

fn solve_linear_system(
    a: &Array2<f64>,
    b: &ndarray::Array1<f64>,
) -> Result<ndarray::Array1<f64>, String> {
    let (a_flat, b_flat): (Vec<f64>, Vec<f64>) =
        (a.iter().copied().collect(), b.iter().copied().collect());
    scirs2_core::numeric::small_matrix::solve(a.nrows(), &a_flat, &b_flat)
        .map(ndarray::Array1::from)
        .ok_or_else(|| "System is singular or ill-conditioned".to_string())
}

// ---------------------------------------------------------------------------
// Singular Value Decomposition (SVD) — one-sided Jacobi algorithm
// ---------------------------------------------------------------------------

/// Output structure for SVD decomposition exposed to JavaScript via serde.
///
/// Fields are serialised with snake_case names so JavaScript receives
/// `singular_values`, `u`, `u_rows`, `u_cols`, `vt`, `vt_rows`, `vt_cols`.
#[derive(Serialize)]
struct SvdOutput {
    /// Singular values in descending order, length = min(m, n).
    singular_values: Vec<f64>,
    /// U matrix (left singular vectors) in row-major order, m × k.
    u: Vec<f64>,
    /// Number of rows in U.
    u_rows: usize,
    /// Number of columns in U (= k = min(m,n)).
    u_cols: usize,
    /// V^T matrix (right singular vectors) in row-major order, k × n.
    vt: Vec<f64>,
    /// Number of rows in V^T (= k = min(m,n)).
    vt_rows: usize,
    /// Number of columns in V^T.
    vt_cols: usize,
}

/// Compute the Singular Value Decomposition of a 2-D matrix.
///
/// Returns a JavaScript object `{ singular_values, u, u_rows, u_cols,
/// vt, vt_rows, vt_cols }`.  The decomposition satisfies
/// `A ≈ U · diag(singular_values) · Vt` with Frobenius error < 1e-9
/// for well-conditioned matrices up to ~100×100.
///
/// The one-sided Jacobi algorithm used here is pure-Rust and compiles
/// directly to `wasm32-unknown-unknown` without any BLAS/LAPACK dependency.
#[wasm_bindgen]
pub fn svd(arr: &WasmArray) -> Result<JsValue, JsValue> {
    if arr.ndim() != 2 {
        return Err(WasmError::InvalidDimensions("SVD requires a 2D matrix".to_string()).into());
    }

    let matrix = arr
        .data()
        .clone()
        .into_dimensionality::<ndarray::Ix2>()
        .map_err(|e: ndarray::ShapeError| {
            Into::<JsValue>::into(WasmError::ComputationError(e.to_string()))
        })?;

    // Validate: no non-finite entries
    for &v in matrix.iter() {
        if !v.is_finite() {
            return Err(WasmError::InvalidParameter(
                "SVD: matrix contains non-finite values".to_string(),
            )
            .into());
        }
    }

    let output =
        jacobi_svd(&matrix).map_err(|e| Into::<JsValue>::into(WasmError::ComputationError(e)))?;

    serde_wasm_bindgen::to_value(&output).map_err(|e| JsValue::from_str(&e.to_string()))
}

/// One-sided Jacobi SVD: rotations make the columns orthogonal; then their norms are the singular
/// values, the normalised columns `U`, and the product of the rotations `V`.
///
/// `U` and `V` have orthonormal columns also if singular values are zero. The error is relative to
/// the largest singular value.
fn jacobi_svd(a: &Array2<f64>) -> Result<SvdOutput, String> {
    const MAX_SWEEPS: usize = 60;

    let (m, n) = a.dim();
    if m == 0 || n == 0 {
        return Err("SVD: matrix must have non-zero dimensions".to_string());
    }
    if m < n {
        // A^T = V S U^T
        let other = jacobi_svd(&a.t().to_owned())?;
        let transpose = |data: &[f64], rows: usize, cols: usize| -> Vec<f64> {
            (0..rows * cols)
                .map(|i| data[(i % rows) * cols + i / rows])
                .collect()
        };
        return Ok(SvdOutput {
            u: transpose(&other.vt, m, m),
            vt: transpose(&other.u, n, m),
            singular_values: other.singular_values,
            u_rows: m,
            u_cols: m,
            vt_rows: m,
            vt_cols: n,
        });
    }

    let dot = |x: &[f64], y: &[f64]| x.iter().zip(y).map(|(x, y)| x * y).sum::<f64>();
    let rotate = |vectors: &mut [Vec<f64>], p: usize, q: usize, c: f64, s: f64| {
        let (left, right) = vectors.split_at_mut(q);
        for (x, y) in left[p].iter_mut().zip(right[0].iter_mut()) {
            (*x, *y) = (c * *x - s * *y, s * *x + c * *y);
        }
    };

    // With the largest element one, no square of the large ones overflows or underflows
    let largest = a.iter().fold(0.0_f64, |m, x| m.max(x.abs()));
    let unit = if largest > 0.0 { largest } else { 1.0 };
    let mut columns: Vec<Vec<f64>> = a
        .columns()
        .into_iter()
        .map(|column| column.iter().map(|x| x / unit).collect())
        .collect();
    let mut v: Vec<Vec<f64>> = (0..n)
        .map(|i| (0..n).map(|j| f64::from(u8::from(i == j))).collect())
        .collect();

    let mut converged = false;
    for _ in 0..MAX_SWEEPS {
        converged = true;
        for p in 0..n {
            for q in (p + 1)..n {
                let alpha = dot(&columns[p], &columns[p]);
                let beta = dot(&columns[q], &columns[q]);
                let gamma = dot(&columns[p], &columns[q]);
                // Rounding errors of the longer column do not count
                if gamma.abs() <= f64::EPSILON * alpha.max(beta) {
                    continue;
                }
                converged = false;
                let zeta = (beta - alpha) / (2.0 * gamma);
                let t = zeta.signum() / (zeta.abs() + 1.0_f64.hypot(zeta));
                let c = 1.0 / 1.0_f64.hypot(t);
                rotate(&mut columns, p, q, c, c * t);
                rotate(&mut v, p, q, c, c * t);
            }
        }
        if converged {
            break;
        }
    }
    if !converged {
        return Err(format!("SVD: no convergence in {MAX_SWEEPS} sweeps"));
    }

    let norms: Vec<f64> = columns.iter().map(|x| dot(x, x).sqrt()).collect();
    let mut order: Vec<usize> = (0..n).collect();
    order.sort_by(|&a, &b| norms[b].total_cmp(&norms[a]));

    // Columns that are nothing but rounding errors are replaced by any orthogonal direction
    let mut u: Vec<Vec<f64>> = Vec::with_capacity(n);
    let orthogonal = |u: &[Vec<f64>], mut x: Vec<f64>| {
        for _ in 0..2 {
            for other in u {
                let projection = dot(other, &x);
                x.iter_mut()
                    .zip(other)
                    .for_each(|(x, other)| *x -= projection * other);
            }
        }
        let norm = dot(&x, &x).sqrt();
        (x, norm)
    };
    for &j in &order {
        let (mut x, mut norm) = orthogonal(&u, columns[j].clone());
        if norm <= 0.5 * norms[j] || norm == 0.0 {
            for i in 0..m {
                let unit_vector = (0..m).map(|k| f64::from(u8::from(k == i))).collect();
                let (candidate, size) = orthogonal(&u, unit_vector);
                if i == 0 || size > norm {
                    (x, norm) = (candidate, size);
                }
            }
        }
        x.iter_mut().for_each(|x| *x /= norm);
        u.push(x);
    }

    Ok(SvdOutput {
        singular_values: order.iter().map(|&j| norms[j] * unit).collect(),
        u: (0..m * n).map(|i| u[i % n][i / n]).collect(),
        u_rows: m,
        u_cols: n,
        vt: order.iter().flat_map(|&j| v[j].iter().copied()).collect(),
        vt_rows: n,
        vt_cols: n,
    })
}

// ---------------------------------------------------------------------------
// SVD tests
// ---------------------------------------------------------------------------
#[cfg(test)]
mod svd_tests {
    use super::*;
    use scirs2_core::ndarray::array;

    fn frobenius_err(
        a: &Array2<f64>,
        u: &[f64],
        s: &[f64],
        vt: &[f64],
        m: usize,
        k: usize,
        n: usize,
    ) -> f64 {
        // Reconstruct A from U · diag(s) · Vt and measure ‖A - Â‖_F.
        let mut err_sq = 0.0_f64;
        for i in 0..m {
            for j in 0..n {
                let mut val = 0.0;
                for r in 0..k {
                    val += u[i * k + r] * s[r] * vt[r * n + j];
                }
                let orig = a[[i, j]];
                err_sq += (orig - val).powi(2);
            }
        }
        err_sq.sqrt()
    }

    #[test]
    fn test_svd_identity_3x3() {
        let a = array![[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]];
        let result = jacobi_svd(&a).expect("jacobi_svd identity 3x3");
        assert_eq!(result.singular_values.len(), 3);
        let mut sv = result.singular_values.clone();
        sv.sort_by(|a, b| b.partial_cmp(a).unwrap_or(std::cmp::Ordering::Equal));
        for &s in &sv {
            assert!((s - 1.0).abs() < 1e-9, "singular value {s} should be 1.0");
        }
    }

    #[test]
    fn test_svd_diagonal_3x3() {
        let a = array![[3.0, 0.0, 0.0], [0.0, 2.0, 0.0], [0.0, 0.0, 1.0]];
        let result = jacobi_svd(&a).expect("jacobi_svd diagonal 3x3");
        let sv = &result.singular_values;
        assert_eq!(sv.len(), 3);
        // Descending order
        assert!((sv[0] - 3.0).abs() < 1e-9, "sv[0]={}", sv[0]);
        assert!((sv[1] - 2.0).abs() < 1e-9, "sv[1]={}", sv[1]);
        assert!((sv[2] - 1.0).abs() < 1e-9, "sv[2]={}", sv[2]);
    }

    #[test]
    fn test_svd_reconstruction_4x3() {
        // Non-square tall matrix
        let a = array![
            [1.0, 2.0, 3.0],
            [4.0, 5.0, 6.0],
            [7.0, 8.0, 9.0],
            [10.0, 11.0, 12.0]
        ];
        let m = 4;
        let k = 3;
        let n = 3;
        let result = jacobi_svd(&a).expect("jacobi_svd 4x3");
        assert_eq!(result.u_rows, m);
        assert_eq!(result.u_cols, k);
        assert_eq!(result.vt_rows, k);
        assert_eq!(result.vt_cols, n);
        let err = frobenius_err(&a, &result.u, &result.singular_values, &result.vt, m, k, n);
        assert!(err < 1e-9, "Frobenius reconstruction error = {err}");
    }

    #[test]
    fn test_svd_reconstruction_2x4() {
        // Non-square wide matrix
        let a = array![[1.0, 2.0, 3.0, 4.0], [5.0, 6.0, 7.0, 8.0]];
        let m = 2;
        let k = 2;
        let n = 4;
        let result = jacobi_svd(&a).expect("jacobi_svd 2x4");
        assert_eq!(result.u_rows, m);
        assert_eq!(result.u_cols, k);
        assert_eq!(result.vt_rows, k);
        assert_eq!(result.vt_cols, n);
        let err = frobenius_err(&a, &result.u, &result.singular_values, &result.vt, m, k, n);
        assert!(err < 1e-9, "Frobenius reconstruction error = {err}");
    }

    #[test]
    fn test_svd_rank_deficient_2x2() {
        // Rank-1 matrix: [[1,2],[2,4]]
        let a = array![[1.0, 2.0], [2.0, 4.0]];
        let result = jacobi_svd(&a).expect("jacobi_svd rank-deficient 2x2");
        let sv = &result.singular_values;
        // One non-zero singular value, one near-zero.
        let max_sv = sv.iter().cloned().fold(f64::NEG_INFINITY, f64::max);
        let min_sv = sv.iter().cloned().fold(f64::INFINITY, f64::min);
        assert!(
            max_sv > 0.1,
            "max singular value should be significant: {max_sv}"
        );
        assert!(
            min_sv < 1e-10,
            "min singular value should be near-zero: {min_sv}"
        );
    }

    fn assert_orthonormal_rows(x: &[f64], count: usize, len: usize) {
        for i in 0..count {
            for j in 0..count {
                let product: f64 = (0..len).map(|k| x[i * len + k] * x[j * len + k]).sum();
                let expected = f64::from(u8::from(i == j));
                assert!((product - expected).abs() < 1e-13, "{i} {j}: {product}");
            }
        }
    }

    /// Singular values of a Vandermonde matrix and its transpose from NumPy, in several units; the
    /// vectors of a matrix of rank one are orthonormal, too.
    #[test]
    fn factors_do_not_depend_on_the_unit() {
        let tall = Array2::from_shape_fn((5, 3), |(i, j)| (i as f64 + 1.0).powi(j as i32));
        let ones = Array2::from_elem((4, 3), 1.0);
        let expected = [
            32.156_333_925_677_76,
            2.197_733_237_828_421,
            0.374_375_581_000_029_3,
        ];
        for unit in [1e-200, 1e-15, 1.0, 1e200] {
            for (a, values) in [
                (tall.clone(), expected),
                (tall.t().to_owned(), expected),
                (ones.clone(), [12.0_f64.sqrt(), 0.0, 0.0]),
                (ones.t().to_owned(), [12.0_f64.sqrt(), 0.0, 0.0]),
                (Array2::zeros((3, 4)), [0.0; 3]),
            ] {
                let (m, n) = a.dim();
                let found = jacobi_svd(&(&a * unit)).expect("svd");
                for (x, y) in found.singular_values.iter().zip(values) {
                    assert!((x / unit - y).abs() < 1e-12, "{unit} {x} {y}");
                }
                let u = Array2::from_shape_vec((m, 3), found.u).expect("u");
                let u_rows: Vec<f64> = u.t().iter().copied().collect();
                assert_orthonormal_rows(&u_rows, 3, m);
                assert_orthonormal_rows(&found.vt, 3, n);
                let vt = Array2::from_shape_vec((3, n), found.vt).expect("vt");
                let s = Array2::from_diag(&ndarray::Array1::from(found.singular_values));
                for (x, y) in u.dot(&s).dot(&vt).iter().zip(&a) {
                    assert!((x / unit - y).abs() < 1e-13, "{x} {y}");
                }
            }
        }
    }

    #[test]
    fn rank_determinant_and_solution_in_several_units() {
        // Elimination without regard to skipped columns found rank 0 here
        let single = array![[0.0, 1.0], [0.0, 0.0]];
        assert_eq!(compute_rank(&single, None), Ok(1));
        let a = array![[4.0, 1.0, 0.0], [1.0, 5.0, 2.0], [0.0, 2.0, 6.0]];
        for unit in [1e-20, 1.0, 1e20] {
            let scaled = &a * unit;
            assert_eq!(compute_rank(&scaled, None), Ok(3));
            let det = compute_det_lu(&scaled) / unit.powi(3);
            assert!((det - 98.0).abs() < 1e-12, "{det}");
            let b = array![1.0, 2.0, 3.0];
            let x = solve_linear_system(&scaled, &b).expect("solution") * unit;
            for (x, y) in x.iter().zip([20.0, 18.0, 43.0]) {
                assert!((x - y / 98.0).abs() < 1e-15, "{x} {y}");
            }
            let inverse = compute_inverse_gauss_jordan(&scaled).expect("inverse") * unit;
            assert!((inverse[[0, 0]] - 26.0 / 98.0).abs() < 1e-15);
        }
        let singular = array![[0.1, 0.2], [0.3, 0.6]];
        assert_eq!(compute_rank(&singular, None), Ok(1));
        assert!(solve_linear_system(&singular, &array![1.0, 2.0]).is_err());
    }

    #[test]
    fn test_svd_non_finite_rejected() {
        let a = array![[1.0, f64::NAN], [2.0, 3.0]];
        let wa = WasmArray::from_array(a.into_dyn());
        let result = svd(&wa);
        assert!(result.is_err(), "SVD with NaN should return Err");
    }
}
