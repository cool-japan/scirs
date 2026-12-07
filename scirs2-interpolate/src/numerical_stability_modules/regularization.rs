//! Regularization and numerical stabilization methods
//!
//! This module provides various regularization techniques and safe arithmetic
//! operations to improve numerical stability in interpolation algorithms.

use scirs2_core::ndarray::{Array1, Array2, ArrayView1, ArrayView2};
use scirs2_core::numeric::{Float, FromPrimitive};
use std::fmt::{Debug, Display};
use std::ops::{AddAssign, SubAssign};

use super::dense::{
    matrix_norm1, max_abs_entry, pivot_threshold, residual_vector, singular_values, LuFactorization,
};
use super::types::{machine_epsilon, StabilityDiagnostics};
use crate::error::{InterpolateError, InterpolateResult};

/// Check if a division operation is numerically safe
pub fn check_safe_division<F>(numerator: F, denominator: F) -> InterpolateResult<F>
where
    F: Float + FromPrimitive + std::fmt::LowerExp,
{
    let eps = machine_epsilon::<F>();
    let min_denominator = eps
        * F::from(1000.0)
            .unwrap_or_else(|| F::from(1000.0).expect("Failed to convert constant to float"));

    if denominator.abs() < min_denominator {
        Err(InterpolateError::NumericalInstability {
            message: format!(
                "Division by very small number: {:.2e} < {:.2e}",
                denominator.abs(),
                min_denominator
            ),
        })
    } else {
        Ok(numerator / denominator)
    }
}

/// Compute safe reciprocal with underflow protection
pub fn safe_reciprocal<F>(value: F) -> InterpolateResult<F>
where
    F: Float + FromPrimitive + std::fmt::LowerExp,
{
    let eps = machine_epsilon::<F>();
    let min_value = eps
        * F::from(1000.0)
            .unwrap_or_else(|| F::from(1000.0).expect("Failed to convert constant to float"));

    if value.abs() < min_value {
        Err(InterpolateError::NumericalInstability {
            message: format!(
                "Cannot compute reciprocal of very small value: {:.2e}",
                value.abs()
            ),
        })
    } else {
        Ok(F::one() / value)
    }
}

/// Apply Tikhonov regularization to a matrix
pub fn apply_tikhonov_regularization<F>(
    matrix: &ArrayView2<F>,
    regularization_parameter: F,
) -> InterpolateResult<Array2<F>>
where
    F: Float + FromPrimitive + Clone + AddAssign,
{
    if matrix.nrows() != matrix.ncols() {
        return Err(InterpolateError::ShapeMismatch {
            expected: "square matrix".to_string(),
            actual: format!("{}x{}", matrix.nrows(), matrix.ncols()),
            object: "Tikhonov regularization".to_string(),
        });
    }

    let n = matrix.nrows();
    let mut regularized = matrix.to_owned();

    // Add regularization to diagonal elements
    for i in 0..n {
        regularized[(i, i)] += regularization_parameter;
    }

    Ok(regularized)
}

/// Apply adaptive regularization based on matrix properties
pub fn apply_adaptive_regularization<F>(
    matrix: &ArrayView2<F>,
    diagnostics: &StabilityDiagnostics<F>,
) -> InterpolateResult<Array2<F>>
where
    F: Float + FromPrimitive + Debug + Display + AddAssign + SubAssign + Clone,
{
    // Calculate adaptive regularization parameter
    let base_regularization = diagnostics.machine_epsilon;

    let adaptive_factor = if let Some(min_sv) = diagnostics.min_singular_value {
        if let Some(max_sv) = diagnostics.max_singular_value {
            // Use condition number to determine regularization strength
            let condition_ratio = max_sv / min_sv.max(diagnostics.machine_epsilon);
            let log_condition = condition_ratio.ln().max(F::one());
            log_condition.sqrt()
        } else {
            F::from(10.0)
                .unwrap_or_else(|| F::from(10.0).expect("Failed to convert constant to float"))
        }
    } else {
        F::from(10.0).unwrap_or_else(|| F::from(10.0).expect("Failed to convert constant to float"))
    };

    let regularization_param = base_regularization * adaptive_factor;

    apply_tikhonov_regularization(matrix, regularization_param)
}

/// Detect various numerical edge cases in a matrix
pub fn detect_edge_cases<F>(
    matrix: &ArrayView2<F>,
) -> InterpolateResult<super::types::EdgeCaseReport<F>>
where
    F: Float + FromPrimitive + Debug + Display + AddAssign + SubAssign + std::ops::MulAssign,
{
    let n = matrix.nrows();
    if n == 0 {
        return Err(InterpolateError::InvalidInput {
            message: "Cannot analyze empty matrix".to_string(),
        });
    }

    let mut report = super::types::EdgeCaseReport::default();

    // Check for near-singularity
    report.is_nearly_singular = is_nearly_singular(matrix);

    // Check diagonal dominance
    report.has_diagonal_dominance = super::condition::check_diagonal_dominance(matrix);

    // Count zero diagonal elements
    report.zero_diagonal_count = super::condition::count_zero_diagonal_elements(matrix);

    // Estimate numerical rank
    report.numerical_rank = Some(estimate_numerical_rank(matrix));

    // Determine recommended treatment
    report.recommended_treatment = determine_treatment(&report);

    // Generate issue description
    report.issue_description = generate_issue_description(&report);

    Ok(report)
}

/// Check if matrix is nearly singular
///
/// The matrix is nearly singular when its reciprocal condition number is at rounding level:
/// either the LU factorization (partial pivoting) meets a pivot `|u_kk| <= n eps max|A|`, or
/// the Hager/Higham estimate of the 1-norm condition number `||A||_1 ||A^-1||_1` is at least
/// `1 / (n eps)`.  Both criteria are relative to the matrix (invariant under scaling).  A
/// non-square matrix is reported as singular.
fn is_nearly_singular<F>(matrix: &ArrayView2<F>) -> bool
where
    F: Float + FromPrimitive + Debug + Display + AddAssign + SubAssign,
{
    let n = matrix.nrows();
    if n == 0 || matrix.ncols() != n {
        return true;
    }
    let lu = match LuFactorization::factor(matrix) {
        Ok(lu) => lu,
        Err(_) => return true,
    };
    let eps = machine_epsilon::<F>();
    let n_f = F::from_usize(n).unwrap_or_else(F::one);
    match lu.inverse_norm1_estimate() {
        Ok(inverse_norm) => {
            let condition = matrix_norm1(matrix) * inverse_norm;
            !condition.is_finite() || condition * n_f * eps >= F::one()
        }
        Err(_) => true,
    }
}

/// Estimate the numerical rank of a square matrix
///
/// For `n <= 100` this is the number of singular values larger than `n eps sigma_max`; for
/// larger matrices (where the singular values are not computed) it is the number of LU
/// pivots (partial pivoting) larger than `n eps max|A|`, which is an upper bound of the rank.
fn estimate_numerical_rank<F>(matrix: &ArrayView2<F>) -> usize
where
    F: Float + FromPrimitive + Debug + Display + AddAssign + SubAssign,
{
    let n = matrix.nrows();
    if n <= super::condition::SVD_CONDITION_MAX_ORDER {
        if let Ok(sigma) = singular_values(matrix) {
            let max = sigma.first().copied().unwrap_or_else(F::zero);
            let threshold = machine_epsilon::<F>()
                * F::from_usize(n.max(matrix.ncols())).unwrap_or_else(F::one)
                * max;
            return sigma.iter().filter(|s| **s > threshold).count();
        }
    }
    rank_from_lu_pivots(matrix)
}

/// Number of pivots larger than `n eps max|A|` in an unpivoted-failure-tolerant LU sweep.
fn rank_from_lu_pivots<F>(matrix: &ArrayView2<F>) -> usize
where
    F: Float + FromPrimitive + Debug + Display + AddAssign + SubAssign,
{
    let n = matrix.nrows();
    let threshold = pivot_threshold(n, max_abs_entry(matrix));
    let mut a = matrix.to_owned();
    let mut rank = 0;
    for k in 0..n.min(matrix.ncols()) {
        let mut row = k;
        let mut best = a[(k, k)].abs();
        for i in (k + 1)..n {
            if a[(i, k)].abs() > best {
                best = a[(i, k)].abs();
                row = i;
            }
        }
        if best <= threshold {
            continue; // skip a negligible column: its pivot does not count
        }
        rank += 1;
        if row != k {
            for j in 0..a.ncols() {
                let t = a[(k, j)];
                a[(k, j)] = a[(row, j)];
                a[(row, j)] = t;
            }
        }
        let pivot = a[(k, k)];
        for i in (k + 1)..n {
            let f = a[(i, k)] / pivot;
            for j in (k + 1)..a.ncols() {
                let akj = a[(k, j)];
                a[(i, j)] -= f * akj;
            }
        }
    }
    rank
}

/// Determine appropriate treatment based on edge case analysis
fn determine_treatment<F>(
    report: &super::types::EdgeCaseReport<F>,
) -> super::types::EdgeCaseTreatment
where
    F: Float + FromPrimitive + Debug + Display + AddAssign + SubAssign,
{
    use super::types::EdgeCaseTreatment;

    if report.is_nearly_singular {
        if report.zero_diagonal_count > 0 {
            EdgeCaseTreatment::Pivoting
        } else {
            EdgeCaseTreatment::TikhonovRegularization
        }
    } else if !report.has_diagonal_dominance {
        EdgeCaseTreatment::Preconditioning
    } else if report.zero_diagonal_count > 0 {
        EdgeCaseTreatment::Pivoting
    } else {
        EdgeCaseTreatment::None
    }
}

/// Generate human-readable description of detected issues
fn generate_issue_description<F>(report: &super::types::EdgeCaseReport<F>) -> String
where
    F: Float + FromPrimitive + Debug + Display + AddAssign + SubAssign,
{
    let mut issues = Vec::new();

    if report.is_nearly_singular {
        issues.push("Matrix is nearly singular".to_string());
    }

    if !report.has_diagonal_dominance {
        issues.push("Matrix lacks diagonal dominance".to_string());
    }

    if report.zero_diagonal_count > 0 {
        issues.push(format!(
            "{} zero diagonal elements detected",
            report.zero_diagonal_count
        ));
    }

    if let Some(rank) = report.numerical_rank {
        if rank < report.zero_diagonal_count + report.zero_diagonal_count {
            issues.push(format!(
                "Matrix appears rank-deficient (estimated rank: {})",
                rank
            ));
        }
    }

    if issues.is_empty() {
        "No numerical issues detected".to_string()
    } else {
        issues.join("; ")
    }
}

/// Apply iterative refinement to improve solution accuracy
///
/// `lu_factors` and `permutation` are the compact LU factors and the row permutation of
/// `original_matrix` as returned by [`LuFactorization::factors`] /
/// [`LuFactorization::permutation`] (row `i` of `P A` is row `permutation[i]` of `A`).  The
/// residual `b - A x` is evaluated in working precision, the correction is obtained from the
/// factors, and a correction is accepted only if it reduces the residual (infinity norm);
/// iteration stops when the residual is at rounding level relative to `||A|| ||x|| + ||b||`.
pub fn iterative_refinement<F>(
    original_matrix: &ArrayView2<F>,
    lu_factors: &ArrayView2<F>,
    permutation: &[usize],
    original_rhs: &ArrayView1<F>,
    initial_solution: &ArrayView1<F>,
    max_iterations: usize,
) -> InterpolateResult<Array1<F>>
where
    F: Float + FromPrimitive + Debug + Display + AddAssign + SubAssign + Clone,
{
    let n = original_matrix.nrows();
    if lu_factors.dim() != (n, n) || permutation.len() != n || original_rhs.len() != n {
        return Err(InterpolateError::ShapeMismatch {
            expected: format!("{n}x{n} LU factors, permutation and right-hand side of length {n}"),
            actual: format!(
                "{}x{} factors, {} permutation entries, {} right-hand side entries",
                lu_factors.nrows(),
                lu_factors.ncols(),
                permutation.len(),
                original_rhs.len()
            ),
            object: "iterative refinement".to_string(),
        });
    }
    let eps = machine_epsilon::<F>();
    let inf_norm = |v: &Array1<F>| v.iter().fold(F::zero(), |m, x| m.max(x.abs()));
    let matrix_inf_norm = (0..n).fold(F::zero(), |m, i| {
        let row_sum = (0..n).fold(F::zero(), |s, j| s + original_matrix[(i, j)].abs());
        m.max(row_sum)
    });

    let mut solution = initial_solution.to_owned();
    let mut residual = residual_vector(original_matrix, &solution.view(), original_rhs);
    let mut residual_norm = inf_norm(&residual);

    for _ in 0..max_iterations {
        let tolerance =
            eps * (matrix_inf_norm * inf_norm(&solution) + inf_norm(&original_rhs.to_owned()));
        if residual_norm <= tolerance {
            break;
        }

        // Solve for correction: L U delta = P residual
        let correction = solve_with_lu_factors(lu_factors, permutation, &residual.view())?;
        let mut candidate = solution.clone();
        for i in 0..n {
            candidate[i] += correction[i];
        }
        let candidate_residual = residual_vector(original_matrix, &candidate.view(), original_rhs);
        let candidate_norm = inf_norm(&candidate_residual);
        if candidate_norm < residual_norm {
            solution = candidate;
            residual = candidate_residual;
            residual_norm = candidate_norm;
        } else {
            break; // no further improvement possible in working precision
        }
    }

    Ok(solution)
}

/// Solve linear system using precomputed pivoted LU factors
fn solve_with_lu_factors<F>(
    lu_factors: &ArrayView2<F>,
    permutation: &[usize],
    rhs: &ArrayView1<F>,
) -> InterpolateResult<Array1<F>>
where
    F: Float + FromPrimitive + Debug + Display + AddAssign + SubAssign + Clone,
{
    let n = lu_factors.nrows();

    // Forward substitution (L * y = P b)
    let mut y = Array1::zeros(n);
    for i in 0..n {
        let mut sum = rhs[permutation[i]];
        for j in 0..i {
            sum -= lu_factors[(i, j)] * y[j];
        }
        y[i] = sum; // L has unit diagonal
    }

    // Back substitution (U * x = y)
    let mut x = Array1::zeros(n);
    for i in (0..n).rev() {
        let mut sum = y[i];
        for j in (i + 1)..n {
            sum -= lu_factors[(i, j)] * x[j];
        }

        let diagonal = lu_factors[(i, i)];
        if diagonal == F::zero() {
            return Err(InterpolateError::NumericalInstability {
                message: format!("Zero diagonal element at position {}", i),
            });
        }

        x[i] = sum / diagonal;
    }

    Ok(x)
}

/// Apply preconditioning to improve matrix condition
pub fn apply_preconditioning<F>(
    matrix: &ArrayView2<F>,
    preconditioner_type: PreconditionerType,
) -> InterpolateResult<(Array2<F>, Array2<F>)>
where
    F: Float + FromPrimitive + Debug + Display + AddAssign + SubAssign + Clone,
{
    match preconditioner_type {
        PreconditionerType::Diagonal => diagonal_preconditioning(matrix),
        PreconditionerType::IncompleteCholesky => incomplete_cholesky_preconditioning(matrix),
        PreconditionerType::Jacobi => jacobi_preconditioning(matrix),
    }
}

/// Types of preconditioners available
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum PreconditionerType {
    /// Simple diagonal preconditioning
    Diagonal,
    /// Incomplete Cholesky factorization
    IncompleteCholesky,
    /// Jacobi preconditioning
    Jacobi,
}

/// Apply diagonal preconditioning
fn diagonal_preconditioning<F>(matrix: &ArrayView2<F>) -> InterpolateResult<(Array2<F>, Array2<F>)>
where
    F: Float + FromPrimitive + Debug + Display + AddAssign + SubAssign + Clone,
{
    let n = matrix.nrows();
    let mut preconditioner = Array2::zeros((n, n));
    let mut inv_preconditioner = Array2::zeros((n, n));

    let eps = machine_epsilon::<F>();

    for i in 0..n {
        let diag_val = matrix[(i, i)];
        if diag_val.abs() < eps {
            return Err(InterpolateError::NumericalInstability {
                message: format!("Zero diagonal element at position {}", i),
            });
        }

        let sqrt_diag = diag_val.abs().sqrt();
        preconditioner[(i, i)] = sqrt_diag;
        inv_preconditioner[(i, i)] = F::one() / sqrt_diag;
    }

    Ok((preconditioner, inv_preconditioner))
}

/// Apply incomplete Cholesky preconditioning (simplified version)
fn incomplete_cholesky_preconditioning<F>(
    matrix: &ArrayView2<F>,
) -> InterpolateResult<(Array2<F>, Array2<F>)>
where
    F: Float + FromPrimitive + Debug + Display + AddAssign + SubAssign + Clone,
{
    // Simplified IC(0) - only diagonal and original non-zero pattern
    let n = matrix.nrows();
    let mut l = Array2::zeros((n, n));

    // Incomplete Cholesky factorization
    for i in 0..n {
        // Compute diagonal element
        let mut sum = F::zero();
        for k in 0..i {
            sum += l[(i, k)] * l[(i, k)];
        }

        let diag_candidate = matrix[(i, i)] - sum;
        if diag_candidate <= F::zero() {
            return Err(InterpolateError::NumericalInstability {
                message: format!("Non-positive definite matrix at position {}", i),
            });
        }

        l[(i, i)] = diag_candidate.sqrt();

        // Compute lower triangular elements
        for j in (i + 1)..n {
            if matrix[(j, i)] != F::zero() {
                // Only fill existing non-zeros
                let mut sum = F::zero();
                for k in 0..i {
                    sum += l[(i, k)] * l[(j, k)];
                }
                l[(j, i)] = (matrix[(j, i)] - sum) / l[(i, i)];
            }
        }
    }

    let l_transpose = transpose_matrix(&l.view());
    Ok((l, l_transpose))
}

/// Apply Jacobi preconditioning
fn jacobi_preconditioning<F>(matrix: &ArrayView2<F>) -> InterpolateResult<(Array2<F>, Array2<F>)>
where
    F: Float + FromPrimitive + Debug + Display + AddAssign + SubAssign + Clone,
{
    diagonal_preconditioning(matrix) // Jacobi is same as diagonal for preconditioning
}

/// Transpose a matrix
fn transpose_matrix<F>(matrix: &ArrayView2<F>) -> Array2<F>
where
    F: Clone + scirs2_core::numeric::Zero,
{
    let (rows, cols) = matrix.dim();
    let mut result = Array2::zeros((cols, rows));

    for i in 0..rows {
        for j in 0..cols {
            result[(j, i)] = matrix[(i, j)].clone();
        }
    }

    result
}

#[cfg(test)]
mod tests {
    use super::*;
    use scirs2_core::ndarray::Array2;

    #[test]
    fn test_safe_division() {
        assert!(check_safe_division(1.0, 2.0).is_ok());
        assert!(check_safe_division(1.0, 1e-20).is_err());
    }

    #[test]
    fn test_safe_reciprocal() {
        assert!(safe_reciprocal(2.0).is_ok());
        assert_eq!(safe_reciprocal(2.0).expect("Operation failed"), 0.5);
        assert!(safe_reciprocal(1e-20).is_err());
    }

    #[test]
    fn test_tikhonov_regularization() {
        let matrix =
            Array2::from_shape_vec((2, 2), vec![1.0, 0.5, 0.5, 1.0]).expect("Operation failed");
        let regularized =
            apply_tikhonov_regularization(&matrix.view(), 0.1).expect("Operation failed");

        assert_eq!(regularized[(0, 0)], 1.1);
        assert_eq!(regularized[(1, 1)], 1.1);
        assert_eq!(regularized[(0, 1)], 0.5);
        assert_eq!(regularized[(1, 0)], 0.5);
    }

    #[test]
    fn test_edge_case_detection() {
        let singular_matrix =
            Array2::from_shape_vec((2, 2), vec![1.0, 2.0, 2.0, 4.0]).expect("Operation failed");
        let report = detect_edge_cases(&singular_matrix.view()).expect("Operation failed");

        assert!(report.is_nearly_singular);
    }

    #[test]
    fn test_diagonal_preconditioning() {
        let matrix =
            Array2::from_shape_vec((2, 2), vec![4.0, 1.0, 1.0, 9.0]).expect("Operation failed");
        let (precond, inv_precond) =
            diagonal_preconditioning(&matrix.view()).expect("Operation failed");

        assert!((precond[(0, 0)] - 2.0).abs() < 1e-10);
        assert!((precond[(1, 1)] - 3.0).abs() < 1e-10);
        assert!((inv_precond[(0, 0)] - 0.5).abs() < 1e-10);
        assert!((inv_precond[(1, 1)] - 1.0 / 3.0).abs() < 1e-10);
    }

    #[test]
    fn nearly_singular_is_scale_free_and_not_a_diagonal_product() {
        // A diagonal product of tiny entries is not singularity: diag(1e-9 * ones) is perfectly
        // conditioned however many entries there are, at any scale.
        for scale in [1.0, 2.0f64.powi(-60), 2.0f64.powi(60)] {
            let well = Array2::<f64>::eye(40) * (1e-9 * scale);
            let report = detect_edge_cases(&well.view()).expect("edge cases");
            assert!(!report.is_nearly_singular, "scale {scale}");
        }
        // a genuinely nearly singular matrix (two almost equal rows), at any scale
        for scale in [1.0, 2.0f64.powi(-60), 2.0f64.powi(60)] {
            let mut m = Array2::<f64>::eye(5);
            for j in 0..5 {
                m[(4, j)] = m[(3, j)];
            }
            m[(4, 4)] += 1e-17;
            let m = m * scale;
            let report = detect_edge_cases(&m.view()).expect("edge cases");
            assert!(report.is_nearly_singular, "scale {scale}");
        }
        // a 2x2 matrix with a tiny determinant that is well conditioned (diag(1e-6, 1e-6))
        let tiny = Array2::from_diag(&scirs2_core::ndarray::array![1e-6, 1e-6]);
        assert!(
            !detect_edge_cases(&tiny.view())
                .expect("edge cases")
                .is_nearly_singular
        );
    }

    #[test]
    fn iterative_refinement_uses_the_row_permutation() {
        // needs pivoting: a zero leading entry
        let a = Array2::from_shape_vec((3, 3), vec![0.0, 2.0, 1.0, 1.0, 1.0, 1.0, 3.0, 0.0, 1.0])
            .expect("shape");
        let x_true = Array1::from_vec(vec![1.0, 2.0, 3.0]);
        let b = a.dot(&x_true);
        let lu = LuFactorization::factor(&a.view()).expect("factor");
        // a deliberately perturbed start
        let start = Array1::from_vec(vec![1.01, 1.98, 3.02]);
        let refined = iterative_refinement(
            &a.view(),
            &lu.factors().view(),
            lu.permutation(),
            &b.view(),
            &start.view(),
            5,
        )
        .expect("refine");
        for i in 0..3 {
            assert!((refined[i] - x_true[i]).abs() < 1e-14, "component {i}");
        }
    }

    #[test]
    fn test_numerical_rank_estimation() {
        let full_rank =
            Array2::from_shape_vec((2, 2), vec![1.0, 0.0, 0.0, 1.0]).expect("Operation failed");
        let rank_deficient =
            Array2::from_shape_vec((2, 2), vec![1e-20, 0.0, 0.0, 1.0]).expect("Operation failed");

        assert_eq!(estimate_numerical_rank(&full_rank.view()), 2);
        assert_eq!(estimate_numerical_rank(&rank_deficient.view()), 1);
    }
}
