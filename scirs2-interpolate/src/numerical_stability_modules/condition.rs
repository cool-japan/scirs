//! Condition number estimation algorithms
//!
//! Two estimators are provided, both based on real factorizations of the matrix:
//!
//! * for matrices of order `n <= 100` ([`estimate_condition_svd`]) the **2-norm condition
//!   number** `sigma_max / sigma_min` is computed from the singular values (one-sided Jacobi
//!   iteration, see [`super::dense::singular_values`]); the singular values also give the
//!   numerical rank;
//! * for larger matrices ([`estimate_condition_norm_based`]) the **1-norm condition number**
//!   `||A||_1 * ||A^-1||_1` is estimated from an LU factorization with partial pivoting; the
//!   norm of the inverse comes from the LU factors: every column up to 128 unknowns (the
//!   exact value), a lower bound by Hager's iteration (LAPACK `xLACON`) from four starting
//!   vectors above ([`norm_estimate`](super::norm_estimate)).
//!
//! A matrix that is numerically singular (exactly rank deficient or an LU pivot at rounding
//! level) has condition number `infinity`.

use scirs2_core::ndarray::ArrayView2;
use scirs2_core::numeric::{Float, FromPrimitive};
use std::fmt::{Debug, Display};
use std::ops::{AddAssign, SubAssign};

use super::dense::{cholesky_factor, is_symmetric, matrix_norm1, singular_values, LuFactorization};
use super::types::{classify_stability, ConditionReport, StabilityDiagnostics, StabilityLevel};
use crate::error::{InterpolateError, InterpolateResult};

/// Largest order for which the 2-norm condition number is computed from the singular values.
pub const SVD_CONDITION_MAX_ORDER: usize = 100;

/// Assess the numerical condition of a matrix
///
/// The report contains the condition number (2-norm for `n <= 100`, estimated 1-norm above;
/// see the module documentation), the stability classification and, for symmetric matrices,
/// whether the matrix is positive definite (a Cholesky factorization succeeds).
pub fn assess_matrix_condition<F>(matrix: &ArrayView2<F>) -> InterpolateResult<ConditionReport<F>>
where
    F: Float + FromPrimitive + Debug + Display + AddAssign + SubAssign + 'static,
{
    if matrix.nrows() != matrix.ncols() {
        return Err(InterpolateError::ShapeMismatch {
            expected: "square matrix".to_string(),
            actual: format!("{}x{}", matrix.nrows(), matrix.ncols()),
            object: "condition assessment".to_string(),
        });
    }

    let n = matrix.nrows();
    if n == 0 {
        return Err(InterpolateError::InvalidInput {
            message: "Cannot assess condition of empty matrix".to_string(),
        });
    }

    let mut diagnostics = StabilityDiagnostics {
        is_symmetric: check_symmetry(matrix),
        ..Default::default()
    };
    if diagnostics.is_symmetric {
        diagnostics.is_positive_definite = Some(cholesky_factor(matrix).is_some());
    }

    // Estimate condition number
    let condition_number = estimate_condition_number(matrix, &mut diagnostics)?;
    if diagnostics.max_singular_value.is_none() {
        // n > 100: no singular values; record the upper bound sqrt(||A||_1 ||A||_inf) of the
        // largest one (it sets the scale of the suggested regularization)
        let row_norm = (0..n).fold(F::zero(), |m, i| {
            m.max((0..n).fold(F::zero(), |s, j| s + matrix[(i, j)].abs()))
        });
        diagnostics.max_singular_value = Some((matrix_norm1(matrix) * row_norm).sqrt());
    }

    // Classify stability level
    let stability_level = classify_stability(condition_number);

    // Determine if well-conditioned
    let is_well_conditioned = matches!(
        stability_level,
        StabilityLevel::Excellent | StabilityLevel::Good
    );

    // Suggest regularization if needed
    let recommended_regularization = if !is_well_conditioned {
        Some(suggest_regularization(condition_number, &diagnostics))
    } else {
        None
    };

    Ok(ConditionReport {
        condition_number,
        is_well_conditioned,
        recommended_regularization,
        stability_level,
        diagnostics,
    })
}

/// Check if a matrix is symmetric within numerical tolerance
/// (`|a_ij - a_ji| <= 100 eps max|A|`, relative to the matrix)
pub fn check_symmetry<F>(matrix: &ArrayView2<F>) -> bool
where
    F: Float + FromPrimitive + Debug + Display + AddAssign + SubAssign,
{
    is_symmetric(matrix)
}

/// Assess the condition of `matrix` from its already computed LU factorization `lu`: the
/// condition number is the 1-norm condition number `||A||_1 * ||A^-1||_1` from the LU factors
/// (every column of the inverse up to 128 unknowns, `O(n^3)`; a lower bound by Hager's
/// iteration from four starting vectors above, `O(n^2)`), for every matrix order; no singular
/// values are computed and no second factorization is made.  `diagnostics.is_positive_definite` is determined (by a
/// Cholesky attempt) only for `n <= SVD_CONDITION_MAX_ORDER`, where it costs nothing; it is
/// `None` above.  For the 2-norm condition number use [`assess_matrix_condition`].
pub fn assess_matrix_condition_from_lu<F>(
    matrix: &ArrayView2<F>,
    lu: &LuFactorization<F>,
) -> InterpolateResult<ConditionReport<F>>
where
    F: Float + FromPrimitive + Debug + Display + AddAssign + SubAssign + 'static,
{
    let n = matrix.nrows();
    if matrix.ncols() != n || lu.dim() != n {
        return Err(InterpolateError::ShapeMismatch {
            expected: format!(
                "square matrix of order {} (the order of the factorization)",
                lu.dim()
            ),
            actual: format!("{}x{}", matrix.nrows(), matrix.ncols()),
            object: "condition assessment".to_string(),
        });
    }
    let norm1 = matrix_norm1(matrix);
    let condition_number = lu.condition_estimate()?;
    let mut diagnostics = StabilityDiagnostics {
        is_symmetric: check_symmetry(matrix),
        ..Default::default()
    };
    if diagnostics.is_symmetric && n <= SVD_CONDITION_MAX_ORDER {
        diagnostics.is_positive_definite = Some(cholesky_factor(matrix).is_some());
    }
    let row_norm = (0..n).fold(F::zero(), |m, i| {
        m.max(matrix.row(i).iter().fold(F::zero(), |s, v| s + v.abs()))
    });
    diagnostics.max_singular_value = Some((norm1 * row_norm).sqrt());
    let stability_level = classify_stability(condition_number);
    let is_well_conditioned = matches!(
        stability_level,
        StabilityLevel::Excellent | StabilityLevel::Good
    );
    let recommended_regularization = if is_well_conditioned {
        None
    } else {
        Some(suggest_regularization(condition_number, &diagnostics))
    };
    Ok(ConditionReport {
        condition_number,
        is_well_conditioned,
        recommended_regularization,
        stability_level,
        diagnostics,
    })
}

/// Estimate the condition number with the estimator that fits the matrix order:
/// the 2-norm condition number from the singular values for `n <= 100`
/// ([`estimate_condition_svd`]), the 1-norm condition number from an LU factorization above
/// ([`estimate_condition_norm_based`]).
pub fn estimate_condition_number<F>(
    matrix: &ArrayView2<F>,
    diagnostics: &mut StabilityDiagnostics<F>,
) -> InterpolateResult<F>
where
    F: Float + FromPrimitive + Debug + Display + AddAssign + SubAssign,
{
    if matrix.nrows() == 2 {
        estimate_condition_2x2(matrix, diagnostics)
    } else if matrix.nrows() <= SVD_CONDITION_MAX_ORDER {
        estimate_condition_svd(matrix, diagnostics)
    } else {
        estimate_condition_norm_based(matrix)
    }
}

/// 2-norm condition number of a 2x2 matrix (singular values; same as
/// [`estimate_condition_svd`]).
pub fn estimate_condition_2x2<F>(
    matrix: &ArrayView2<F>,
    diagnostics: &mut StabilityDiagnostics<F>,
) -> InterpolateResult<F>
where
    F: Float + FromPrimitive + Debug + Display + AddAssign + SubAssign,
{
    estimate_condition_svd(matrix, diagnostics)
}

/// 2-norm condition number `sigma_max / sigma_min` from the singular values of `matrix`
/// (one-sided Jacobi iteration).  Fills `max_singular_value`, `min_singular_value` and
/// `estimated_rank` (the number of singular values larger than `n * eps * sigma_max`) of
/// `diagnostics`.  The ratio is returned as computed (a numerically rank-deficient matrix has
/// a ratio of order `1 / eps` or more; an exactly singular one `infinity`).
pub fn estimate_condition_svd<F>(
    matrix: &ArrayView2<F>,
    diagnostics: &mut StabilityDiagnostics<F>,
) -> InterpolateResult<F>
where
    F: Float + FromPrimitive + Debug + Display + AddAssign + SubAssign,
{
    let n = matrix.nrows();
    let sigma = singular_values(matrix)?;
    let (max_singular, min_singular) = match (sigma.first(), sigma.last()) {
        (Some(&max), Some(&min)) => (max, min),
        _ => {
            return Err(InterpolateError::InvalidInput {
                message: "Cannot assess condition of empty matrix".to_string(),
            })
        }
    };

    diagnostics.max_singular_value = Some(max_singular);
    diagnostics.min_singular_value = Some(min_singular);

    let rank_threshold = super::types::machine_epsilon::<F>()
        * F::from_usize(n.max(matrix.ncols())).unwrap_or_else(F::one)
        * max_singular;
    diagnostics.estimated_rank = Some(sigma.iter().filter(|s| **s > rank_threshold).count());

    if min_singular > F::zero() {
        Ok(max_singular / min_singular)
    } else {
        Ok(F::infinity())
    }
}

/// 1-norm condition number `||A||_1 * ||A^-1||_1`, with `||A^-1||_1` from an LU factorization
/// (exact up to 128 unknowns, a lower bound by Hager's iteration above; see
/// [`norm_estimate`](super::norm_estimate)).  A matrix whose LU factorization hits a
/// pivot at rounding level (`|u_kk| <= n eps max|A|`) has condition number `infinity`.
pub fn estimate_condition_norm_based<F>(matrix: &ArrayView2<F>) -> InterpolateResult<F>
where
    F: Float + FromPrimitive + Debug + Display + AddAssign + SubAssign,
{
    if matrix.nrows() != matrix.ncols() {
        return Err(InterpolateError::ShapeMismatch {
            expected: "square matrix".to_string(),
            actual: format!("{}x{}", matrix.nrows(), matrix.ncols()),
            object: "condition estimation".to_string(),
        });
    }
    if matrix.iter().any(|v| !v.is_finite()) {
        return Err(InterpolateError::NumericalInstability {
            message: "condition estimation: the matrix contains NaN or infinite entries"
                .to_string(),
        });
    }
    match LuFactorization::factor(matrix) {
        Ok(lu) => lu.condition_estimate(),
        Err(InterpolateError::NumericalInstability { .. }) => Ok(F::infinity()),
        Err(other) => Err(other),
    }
}

/// Suggest a Tikhonov regularization parameter `mu` for `(A + mu I)`
///
/// The suggestion is `mu = sqrt(eps) * sigma_max` (`sigma_max` from the diagnostics: the
/// largest singular value, or for `n > 100` an upper bound of it), which bounds the condition
/// number of the regularized matrix by about `1 / sqrt(eps)` while perturbing it by only
/// `sqrt(eps)` relative to its norm.  Without a norm in the diagnostics the matrix is assumed
/// to be of unit scale.  This is a suggestion for the caller; nothing in this crate applies it
/// silently.
pub fn suggest_regularization<F>(_condition_number: F, diagnostics: &StabilityDiagnostics<F>) -> F
where
    F: Float + FromPrimitive + Debug + Display + AddAssign + SubAssign,
{
    let scale = diagnostics.max_singular_value.unwrap_or_else(F::one);
    let scale = if scale > F::zero() && scale.is_finite() {
        scale
    } else {
        F::one()
    };
    diagnostics.machine_epsilon.sqrt() * scale
}

/// Check if matrix has diagonal dominance
pub fn check_diagonal_dominance<F>(matrix: &ArrayView2<F>) -> bool
where
    F: Float + FromPrimitive + AddAssign,
{
    let n = matrix.nrows();

    for i in 0..n {
        let diag_val = matrix[(i, i)].abs();
        let mut off_diag_sum = F::zero();

        for j in 0..n {
            if i != j {
                off_diag_sum += matrix[(i, j)].abs();
            }
        }

        if diag_val <= off_diag_sum {
            return false;
        }
    }

    true
}

/// Count zero or near-zero diagonal elements
pub fn count_zero_diagonal_elements<F>(matrix: &ArrayView2<F>) -> usize
where
    F: Float + FromPrimitive,
{
    let n = matrix.nrows();
    // relative to the matrix, so that the count does not depend on the overall scale
    let tolerance = super::types::machine_epsilon::<F>()
        * F::from(100.0).unwrap_or_else(|| F::one())
        * super::dense::max_abs_entry(matrix);

    let mut count = 0;
    for i in 0..n {
        if matrix[(i, i)].abs() < tolerance {
            count += 1;
        }
    }
    count
}

#[cfg(test)]
mod tests {
    use super::*;
    use scirs2_core::ndarray::{array, Array2};

    fn hilbert(n: usize) -> Array2<f64> {
        Array2::from_shape_fn((n, n), |(i, j)| 1.0 / ((i + j + 1) as f64))
    }

    #[test]
    fn test_assess_identity_matrix() {
        let matrix = Array2::<f64>::eye(3);
        let report = assess_matrix_condition(&matrix.view()).expect("Operation failed");

        assert!(report.is_well_conditioned);
        assert_eq!(report.stability_level, StabilityLevel::Excellent);
        assert!((report.condition_number - 1.0).abs() < 1e-14);
        assert_eq!(report.diagnostics.is_positive_definite, Some(true));
        assert_eq!(report.diagnostics.estimated_rank, Some(3));
    }

    #[test]
    fn test_symmetry_check() {
        let symmetric =
            Array2::from_shape_vec((2, 2), vec![1.0, 2.0, 2.0, 3.0]).expect("Operation failed");
        let asymmetric =
            Array2::from_shape_vec((2, 2), vec![1.0, 2.0, 3.0, 4.0]).expect("Operation failed");

        assert!(check_symmetry(&symmetric.view()));
        assert!(!check_symmetry(&asymmetric.view()));
    }

    #[test]
    fn test_diagonal_dominance() {
        let dominant =
            Array2::from_shape_vec((2, 2), vec![3.0, 1.0, 1.0, 3.0]).expect("Operation failed");
        let non_dominant =
            Array2::from_shape_vec((2, 2), vec![1.0, 2.0, 2.0, 1.0]).expect("Operation failed");

        assert!(check_diagonal_dominance(&dominant.view()));
        assert!(!check_diagonal_dominance(&non_dominant.view()));
    }

    #[test]
    fn test_zero_diagonal_count() {
        let matrix =
            Array2::from_shape_vec((3, 3), vec![1.0, 2.0, 3.0, 4.0, 0.0, 6.0, 7.0, 8.0, 0.0])
                .expect("Operation failed");

        assert_eq!(count_zero_diagonal_elements(&matrix.view()), 2);
    }

    #[test]
    fn test_matrix_1_norm() {
        let matrix =
            Array2::from_shape_vec((2, 2), vec![1.0, -2.0, 3.0, -4.0]).expect("Operation failed");
        let norm = matrix_norm1(&matrix.view());

        // Column sums: |1| + |3| = 4, |-2| + |-4| = 6
        // Max column sum = 6
        assert!((norm - 6.0).abs() < 1e-10);
    }

    #[test]
    fn diagonal_matrices_have_the_exact_condition_number() {
        let d = Array2::from_diag(&array![1.0e-3, 2.0, 7.0, 4.0e2]);
        let report = assess_matrix_condition(&d.view()).expect("assess");
        assert!((report.condition_number / 4.0e5 - 1.0).abs() < 1e-14);
        // not symmetric positive definite? It is: all positive
        assert_eq!(report.diagnostics.is_positive_definite, Some(true));
        // negative entries: symmetric but indefinite, same condition number
        let d = Array2::from_diag(&array![1.0e-3, -2.0, 7.0, 4.0e2]);
        let report = assess_matrix_condition(&d.view()).expect("assess");
        assert!((report.condition_number / 4.0e5 - 1.0).abs() < 1e-14);
        assert_eq!(report.diagnostics.is_positive_definite, Some(false));
    }

    #[test]
    fn two_by_two_uses_singular_values_not_eigenvalues() {
        // Nonsymmetric: eigenvalues are both 1 (cond by eigenvalues would be 1), but the
        // singular values are (1 +- sqrt(5)) / 2 -> cond = (3 + sqrt 5) / 2 ... for [[1,1],[0,1]]
        let m = array![[1.0, 1.0], [0.0, 1.0]];
        let report = assess_matrix_condition(&m.view()).expect("assess");
        let want = (3.0 + 5.0f64.sqrt()) / 2.0;
        assert!((report.condition_number / want - 1.0).abs() < 1e-14);
        assert!(!report.diagnostics.is_symmetric);
        assert_eq!(report.diagnostics.is_positive_definite, None);
    }

    #[test]
    fn rank_deficient_matrix_has_infinite_condition_number() {
        let m = array![[1.0, 2.0, 3.0], [2.0, 4.0, 6.0], [1.0, 0.0, 1.0]];
        let report = assess_matrix_condition(&m.view()).expect("assess");
        assert!(report.condition_number > 1.0e15);
        assert_eq!(report.diagnostics.estimated_rank, Some(2));
        assert!(report.stability_level >= StabilityLevel::Marginal);
    }

    #[test]
    fn positive_definiteness_is_not_just_nonsingularity() {
        // symmetric, nonsingular, indefinite (eigenvalues 3 and -1)
        let m = array![[1.0, 2.0], [2.0, 1.0]];
        let report = assess_matrix_condition(&m.view()).expect("assess");
        assert!(report.condition_number.is_finite());
        assert_eq!(report.diagnostics.is_positive_definite, Some(false));
        assert!((report.condition_number - 3.0).abs() < 1e-14);
    }

    #[test]
    fn hilbert_condition_numbers_agree_with_published_values() {
        // Coarse sanity check against the widely published 2-norm condition numbers
        // (524.06 for H_3, 15513.74 for H_4); the high-precision comparison against mpmath
        // values for H_2 .. H_10 is `hilbert_condition_matches_mpmath` in
        // tests/rbf_reference.rs.
        let report = assess_matrix_condition(&hilbert(3).view()).expect("assess");
        assert!((report.condition_number / 524.0568 - 1.0).abs() < 1e-6);
        let report = assess_matrix_condition(&hilbert(4).view()).expect("assess");
        assert!((report.condition_number / 15513.74 - 1.0).abs() < 1e-6);
    }

    #[test]
    fn norm_based_estimate_matches_exact_1_norm_condition() {
        // kappa_1(H_5) = ||H_5||_1 ||H_5^-1||_1 = (137/60) * 413280 = 943656
        let est = estimate_condition_norm_based(&hilbert(5).view()).expect("estimate");
        assert!(est <= 943_656.0 * (1.0 + 1e-8));
        assert!(est >= 943_656.0 / 3.0);
        // singular matrix -> infinity
        let m = array![[1.0, 2.0], [2.0, 4.0]];
        assert!(estimate_condition_norm_based(&m.view())
            .expect("estimate")
            .is_infinite());
    }

    #[test]
    fn large_matrices_use_the_lu_estimate() {
        let n = 120;
        let mut m = Array2::<f64>::eye(n);
        m[(0, 0)] = 1.0e-4;
        let report = assess_matrix_condition(&m.view()).expect("assess");
        assert!((report.condition_number / 1.0e4 - 1.0).abs() < 1e-10);
    }
}
