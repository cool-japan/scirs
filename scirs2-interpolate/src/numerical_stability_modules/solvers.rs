//! Enhanced linear solvers with stability monitoring
//!
//! This module provides linear system solvers that either return a solution that is as
//! accurate as the conditioning of the matrix allows or an error:
//!
//! * [`solve_with_stability_monitoring`] / [`solve_with_enhanced_monitoring`] assess the
//!   matrix (condition number from singular values or an LU-based estimate, symmetry,
//!   positive definiteness, edge cases) and then use a **direct factorization**: Cholesky when
//!   the matrix is symmetric positive definite, otherwise LU with partial pivoting; both are
//!   followed by iterative refinement when the condition number makes it worthwhile.
//! * A matrix that is numerically singular (estimated 1-norm condition number above `1 / eps`,
//!   the rule of [`super::dense::LuFactorization::factor_checked`] shared with the RBF
//!   interpolators, or an LU pivot at rounding level) is an **error** that says what to do; nothing is regularized
//!   silently.
//! * [`solve_with_explicit_strategy`] runs one chosen strategy (LU, Cholesky, Householder QR,
//!   conjugate gradients, restarted GMRES, Tikhonov-regularized LU).  The iterative solvers
//!   return an error when they do not reach the tolerance within their iteration budget.

use scirs2_core::ndarray::{Array1, Array2, ArrayView1, ArrayView2};
use scirs2_core::numeric::{Float, FromPrimitive};
use std::fmt::{Debug, Display};
use std::ops::{AddAssign, SubAssign};

use super::condition::assess_matrix_condition;
use super::dense::{
    cholesky_factor, cholesky_solve, residual_vector, HouseholderQr, LuFactorization,
};
use super::regularization::detect_edge_cases;
use super::types::{
    ConditionReport, ConvergenceInfo, EdgeCaseReport, EnhancedStabilityReport, SolveStrategy,
};
use crate::error::{InterpolateError, InterpolateResult};

fn check_system<F: Float>(matrix: &ArrayView2<F>, rhs: &ArrayView1<F>) -> InterpolateResult<()> {
    if matrix.nrows() != matrix.ncols() {
        return Err(InterpolateError::ShapeMismatch {
            expected: "square matrix".to_string(),
            actual: format!("{}x{}", matrix.nrows(), matrix.ncols()),
            object: "linear system solve".to_string(),
        });
    }

    if matrix.nrows() != rhs.len() {
        return Err(InterpolateError::ShapeMismatch {
            expected: format!("{} elements", matrix.nrows()),
            actual: format!("{} elements", rhs.len()),
            object: "right-hand side vector".to_string(),
        });
    }
    if rhs.iter().any(|v| !v.is_finite()) {
        return Err(InterpolateError::NumericalInstability {
            message: "the right-hand side contains NaN or infinite entries".to_string(),
        });
    }
    Ok(())
}

/// Solve linear system with comprehensive stability monitoring
///
/// Returns the solution and the stability report.  An error is returned when the matrix is
/// numerically singular (estimated 1-norm condition number above `1 / eps`, or an LU pivot at
/// rounding level; the same rule and estimator as the RBF interpolators); see the module documentation.
pub fn solve_with_enhanced_monitoring<F>(
    matrix: &ArrayView2<F>,
    rhs: &ArrayView1<F>,
) -> InterpolateResult<(Array1<F>, EnhancedStabilityReport<F>)>
where
    F: Float
        + FromPrimitive
        + Debug
        + Display
        + AddAssign
        + SubAssign
        + Clone
        + 'static
        + std::ops::MulAssign
        + std::ops::DivAssign,
{
    check_system(matrix, rhs)?;

    // Comprehensive stability analysis
    let condition_report = assess_matrix_condition(matrix)?;
    let edge_case_report = detect_edge_cases(matrix)?;
    let eps = super::types::machine_epsilon::<F>();

    // The condition rule of the crate (see `dense`): one LU factorization, the 1-norm condition
    // number estimate `||A||_1 est(||A^-1||_1)` of it, refusal above 1/eps.  The singular-value
    // number of the report below only steers the choice of the strategy.
    let (lu, _condition) = LuFactorization::factor_checked(matrix)?;

    // Determine optimal solving strategy
    let recommended_strategy = determine_solve_strategy(&condition_report, &edge_case_report);

    // Create convergence info
    let convergence_info = create_convergence_info(&condition_report, recommended_strategy);

    // Iterative refinement pays off once the conditioning costs more than a few digits.
    let refinement_limit = F::from_f64(1e-8).unwrap_or_else(F::epsilon);
    let needs_iterative_refinement = condition_report.condition_number * eps > refinement_limit;

    let enhanced_report = EnhancedStabilityReport {
        condition_report,
        edge_case_report,
        recommended_strategy,
        convergence_info,
        needs_iterative_refinement,
    };

    // Solve using the recommended strategy
    let solution = solve_with_strategy(matrix, rhs, &enhanced_report, Some(&lu))?;

    Ok((solution, enhanced_report))
}

/// Solve linear system with basic stability monitoring
///
/// A direct solve (Cholesky for symmetric positive definite matrices, otherwise pivoted LU,
/// with iterative refinement for ill-conditioned matrices); an error for numerically singular
/// matrices.  See [`solve_with_enhanced_monitoring`].
pub fn solve_with_stability_monitoring<F>(
    matrix: &ArrayView2<F>,
    rhs: &ArrayView1<F>,
) -> InterpolateResult<Array1<F>>
where
    F: Float
        + FromPrimitive
        + Debug
        + Display
        + AddAssign
        + SubAssign
        + Clone
        + 'static
        + std::ops::MulAssign
        + std::ops::DivAssign,
{
    let (solution, _report) = solve_with_enhanced_monitoring(matrix, rhs)?;
    Ok(solution)
}

/// Solve with one explicitly chosen strategy.
///
/// The matrix is analysed for the report, but the strategy is the caller's choice and a
/// numerically singular matrix is not rejected up front (the chosen solver reports its own
/// failure: a pivot at rounding level, a non-positive-definite matrix for
/// [`SolveStrategy::DirectCholesky`], no convergence within the iteration budget for the
/// iterative methods).  [`SolveStrategy::Regularized`] solves the Tikhonov-regularized system
/// `(A + mu I) x = b` with `mu` the recommended regularization of the condition report.
pub fn solve_with_explicit_strategy<F>(
    matrix: &ArrayView2<F>,
    rhs: &ArrayView1<F>,
    strategy: SolveStrategy,
) -> InterpolateResult<(Array1<F>, EnhancedStabilityReport<F>)>
where
    F: Float
        + FromPrimitive
        + Debug
        + Display
        + AddAssign
        + SubAssign
        + Clone
        + 'static
        + std::ops::MulAssign
        + std::ops::DivAssign,
{
    check_system(matrix, rhs)?;
    let condition_report = assess_matrix_condition(matrix)?;
    let edge_case_report = detect_edge_cases(matrix)?;
    let convergence_info = create_convergence_info(&condition_report, strategy);
    let eps = super::types::machine_epsilon::<F>();
    let needs_iterative_refinement =
        condition_report.condition_number * eps > F::from_f64(1e-8).unwrap_or_else(F::epsilon);
    let report = EnhancedStabilityReport {
        condition_report,
        edge_case_report,
        recommended_strategy: strategy,
        convergence_info,
        needs_iterative_refinement,
    };
    let solution = solve_with_strategy(matrix, rhs, &report, None)?;
    Ok((solution, report))
}

/// Solve using the recommended strategy from stability analysis
fn solve_with_strategy<F>(
    matrix: &ArrayView2<F>,
    rhs: &ArrayView1<F>,
    report: &EnhancedStabilityReport<F>,
    factorization: Option<&LuFactorization<F>>,
) -> InterpolateResult<Array1<F>>
where
    F: Float
        + FromPrimitive
        + Debug
        + Display
        + AddAssign
        + SubAssign
        + Clone
        + std::ops::DivAssign,
{
    match report.recommended_strategy {
        SolveStrategy::DirectLU => solve_direct_lu(matrix, rhs, report, factorization),
        SolveStrategy::DirectCholesky => solve_direct_cholesky(matrix, rhs, report),
        SolveStrategy::DirectQR => solve_direct_qr(matrix, rhs, report),
        SolveStrategy::IterativeCG => solve_iterative_cg(matrix, rhs, report),
        SolveStrategy::IterativeGMRES => solve_iterative_gmres(matrix, rhs, report),
        SolveStrategy::Regularized => solve_regularized(matrix, rhs, report),
    }
}

/// Solve using LU decomposition with partial pivoting and optional iterative refinement
fn solve_direct_lu<F>(
    matrix: &ArrayView2<F>,
    rhs: &ArrayView1<F>,
    report: &EnhancedStabilityReport<F>,
    factorization: Option<&LuFactorization<F>>,
) -> InterpolateResult<Array1<F>>
where
    F: Float + FromPrimitive + Debug + Display + AddAssign + SubAssign + Clone,
{
    let owned;
    let lu = match factorization {
        Some(lu) => lu,
        None => {
            owned = LuFactorization::factor(matrix)?;
            &owned
        }
    };
    if report.needs_iterative_refinement {
        lu.solve_refined(matrix, rhs, 5)
    } else {
        lu.solve(rhs)
    }
}

/// Solve a symmetric positive definite system with the Cholesky factorization (followed by
/// iterative refinement when recommended); an error if the matrix is not positive definite.
fn solve_direct_cholesky<F>(
    matrix: &ArrayView2<F>,
    rhs: &ArrayView1<F>,
    report: &EnhancedStabilityReport<F>,
) -> InterpolateResult<Array1<F>>
where
    F: Float + FromPrimitive + Debug + Display + AddAssign + SubAssign + Clone,
{
    let l = cholesky_factor(matrix).ok_or_else(|| InterpolateError::NumericalInstability {
        message: "the Cholesky factorization failed: the matrix is not symmetric positive                   definite (use the LU strategy for general matrices)"
            .to_string(),
    })?;
    let mut x = cholesky_solve(&l.view(), rhs);
    if report.needs_iterative_refinement {
        for _ in 0..5 {
            let residual = residual_vector(matrix, &x.view(), rhs);
            let correction = cholesky_solve(&l.view(), &residual.view());
            let mut candidate = x.clone();
            for i in 0..candidate.len() {
                candidate[i] += correction[i];
            }
            let old_norm = residual.iter().fold(F::zero(), |m, v| m.max(v.abs()));
            let new_residual = residual_vector(matrix, &candidate.view(), rhs);
            let new_norm = new_residual.iter().fold(F::zero(), |m, v| m.max(v.abs()));
            if new_norm < old_norm {
                x = candidate;
            } else {
                break;
            }
        }
    }
    Ok(x)
}

/// Solve using QR decomposition by Householder reflections
fn solve_direct_qr<F>(
    matrix: &ArrayView2<F>,
    rhs: &ArrayView1<F>,
    _report: &EnhancedStabilityReport<F>,
) -> InterpolateResult<Array1<F>>
where
    F: Float + FromPrimitive + Debug + Display + AddAssign + SubAssign + Clone,
{
    HouseholderQr::factor(matrix)?.solve(rhs)
}

/// Solve using the (unpreconditioned) Conjugate Gradient method
///
/// For symmetric positive definite matrices only.  The relative residual
/// `||b - A x|| / ||b||` must reach `convergence_info.recommended_tolerance` within
/// `max(expected_iterations, 2 n)` iterations, otherwise an error is returned (the last
/// iterate is never returned silently).
fn solve_iterative_cg<F>(
    matrix: &ArrayView2<F>,
    rhs: &ArrayView1<F>,
    report: &EnhancedStabilityReport<F>,
) -> InterpolateResult<Array1<F>>
where
    F: Float + FromPrimitive + Debug + Display + AddAssign + SubAssign + Clone,
{
    let n = matrix.nrows();
    let max_iterations = report.convergence_info.expected_iterations.max(2 * n);
    let rhs_norm = vector_norm(rhs);
    if rhs_norm == F::zero() {
        return Ok(Array1::zeros(n));
    }
    let tolerance = report.convergence_info.recommended_tolerance * rhs_norm;

    // Initialize solution
    let mut x = Array1::zeros(n);
    let mut r = rhs.to_owned(); // r = b - A*x (x starts at 0)
    let mut p = r.clone();
    let mut rsold = dot_product(&r.view(), &r.view());

    for _iteration in 0..max_iterations {
        if rsold.sqrt() <= tolerance {
            return Ok(x);
        }

        // Compute A*p
        let ap = matrix_vector_multiply(matrix, &p.view())?;

        // Compute step size
        let pap = dot_product(&p.view(), &ap.view());
        // the negation is deliberate: NaN must take the rejecting branch (a >= rewrite would accept it)
        #[allow(clippy::neg_cmp_op_on_partial_ord)]
        if !(pap > F::zero()) {
            return Err(InterpolateError::NumericalInstability {
                message: format!(
                    "conjugate gradients broke down (p'Ap = {pap:?} <= 0): the matrix is not                      symmetric positive definite"
                ),
            });
        }
        let alpha = rsold / pap;

        // Update solution and residual
        for i in 0..n {
            x[i] += alpha * p[i];
            r[i] -= alpha * ap[i];
        }

        let rsnew = dot_product(&r.view(), &r.view());

        // Update search direction
        let beta = rsnew / rsold;
        for i in 0..n {
            p[i] = r[i] + beta * p[i];
        }

        rsold = rsnew;
    }

    // Verify with the true residual (the recursively updated one drifts).
    let true_residual = residual_vector(matrix, &x.view(), rhs);
    let true_norm = vector_norm(&true_residual.view());
    if true_norm <= tolerance {
        Ok(x)
    } else {
        Err(InterpolateError::NumericalInstability {
            message: format!(
                "conjugate gradients did not converge in {max_iterations} iterations: relative                  residual {:?} exceeds the tolerance {:?}. Use a direct solver for this matrix",
                true_norm / rhs_norm,
                report.convergence_info.recommended_tolerance
            ),
        })
    }
}

/// Minimum Krylov subspace (restart) dimension used by GMRES, regardless of
/// the condition-number-based iteration estimate. Keeps small-to-moderate
/// systems from restarting more often than necessary.
const GMRES_MIN_RESTART_DIM: usize = 5;

/// Maximum Krylov subspace (restart) dimension. Bounds the O(restart_dim * n)
/// memory and O(restart_dim^2 * n) per-cycle Arnoldi cost for large systems.
const GMRES_MAX_RESTART_DIM: usize = 50;

/// Minimum number of restart cycles attempted before giving up, even when
/// the condition-number-based iteration estimate would suggest fewer.
const GMRES_MIN_RESTART_CYCLES: usize = 5;

/// Hard safety cap on the total number of Krylov (Arnoldi) iterations across
/// all restart cycles combined, bounding worst-case runtime.
const GMRES_MAX_TOTAL_ITERATIONS: usize = 2000;

/// Solve using the restarted GMRES(m) (Generalized Minimal RESidual) method.
///
/// This is the classical Saad-Schultz algorithm:
/// 1. An Arnoldi process builds an orthonormal Krylov basis together with
///    the associated upper Hessenberg matrix.
/// 2. Givens rotations incrementally reduce the Hessenberg matrix to upper
///    triangular form, which both solves the least-squares problem for the
///    current cycle and gives the residual norm at every step for free.
/// 3. Once the Krylov subspace reaches its restart dimension (or the
///    process breaks down / converges early), the small triangular system
///    is solved and the approximate solution is updated; the cycle then
///    restarts from the new residual.
/// 4. Convergence is checked against the true (recomputed) residual norm,
///    both between cycles and once the iteration budget is exhausted.
fn solve_iterative_gmres<F>(
    matrix: &ArrayView2<F>,
    rhs: &ArrayView1<F>,
    report: &EnhancedStabilityReport<F>,
) -> InterpolateResult<Array1<F>>
where
    F: Float + FromPrimitive + Debug + Display + AddAssign + SubAssign + Clone,
{
    let n = matrix.nrows();
    if n == 0 {
        return Ok(Array1::zeros(0));
    }

    // The recommended tolerance is relative to the norm of the right-hand side.
    let rhs_norm = vector_norm(rhs);
    let tolerance = report.convergence_info.recommended_tolerance * rhs_norm;
    let eps = super::types::machine_epsilon::<F>();

    // Krylov subspace dimension for each restart cycle.
    let restart_dim = report
        .convergence_info
        .expected_iterations
        .clamp(GMRES_MIN_RESTART_DIM, GMRES_MAX_RESTART_DIM)
        .min(n);

    // Number of restart cycles: enough to cover the condition-number-based
    // iteration estimate (and at least a handful of full cycles), capped by
    // an absolute safety ceiling on total Krylov iterations.
    let max_restarts = report
        .convergence_info
        .expected_iterations
        .max(n)
        .div_ceil(restart_dim)
        .max(GMRES_MIN_RESTART_CYCLES)
        .min(GMRES_MAX_TOTAL_ITERATIONS.div_ceil(restart_dim));

    let mut x = Array1::<F>::zeros(n);
    let mut total_iterations = 0usize;

    for _cycle in 0..max_restarts {
        // True residual r0 = b - A*x
        let ax = matrix_vector_multiply(matrix, &x.view())?;
        let mut residual = Array1::<F>::zeros(n);
        for i in 0..n {
            residual[i] = rhs[i] - ax[i];
        }
        let beta = vector_norm(&residual.view());

        if beta < tolerance {
            return Ok(x);
        }

        // Orthonormal Krylov basis q_0, q_1, ... built by the Arnoldi process.
        let mut basis: Vec<Array1<F>> = Vec::with_capacity(restart_dim + 1);
        basis.push(residual.mapv(|v| v / beta));

        // Upper Hessenberg matrix produced by the Arnoldi process.
        let mut hessenberg = Array2::<F>::zeros((restart_dim + 1, restart_dim));
        // Accumulated Givens rotation coefficients (one pair per column).
        let mut cos_rot = vec![F::zero(); restart_dim];
        let mut sin_rot = vec![F::zero(); restart_dim];
        // Right-hand side of the incrementally rotated least-squares problem.
        let mut g = Array1::<F>::zeros(restart_dim + 1);
        g[0] = beta;

        let mut steps_used = 0usize;

        for k in 0..restart_dim {
            total_iterations += 1;

            // Arnoldi step: w = A * q_k, orthogonalized (modified
            // Gram-Schmidt) against every previously built basis vector.
            let mut w = matrix_vector_multiply(matrix, &basis[k].view())?;
            for i in 0..=k {
                let h_ik = dot_product(&w.view(), &basis[i].view());
                hessenberg[(i, k)] = h_ik;
                for idx in 0..n {
                    w[idx] -= h_ik * basis[i][idx];
                }
            }
            let h_next = vector_norm(&w.view());
            hessenberg[(k + 1, k)] = h_next;

            // Apply the previously accumulated Givens rotations to the new
            // Hessenberg column.
            for i in 0..k {
                let temp = cos_rot[i] * hessenberg[(i, k)] + sin_rot[i] * hessenberg[(i + 1, k)];
                hessenberg[(i + 1, k)] =
                    -sin_rot[i] * hessenberg[(i, k)] + cos_rot[i] * hessenberg[(i + 1, k)];
                hessenberg[(i, k)] = temp;
            }

            // New Givens rotation eliminating the sub-diagonal entry.
            let (c_k, s_k) = givens_rotation(hessenberg[(k, k)], hessenberg[(k + 1, k)]);
            cos_rot[k] = c_k;
            sin_rot[k] = s_k;
            hessenberg[(k, k)] = c_k * hessenberg[(k, k)] + s_k * hessenberg[(k + 1, k)];
            hessenberg[(k + 1, k)] = F::zero();

            let g_k = g[k];
            g[k] = c_k * g_k;
            g[k + 1] = -s_k * g_k;

            steps_used = k + 1;

            // Lucky breakdown: the Krylov subspace already spans the exact
            // solution direction, so there is no orthogonal component left
            // to explore (this is a successful termination, not a failure).
            let breakdown = h_next <= eps * (F::one() + beta);
            let residual_estimate = g[k + 1].abs();

            if breakdown || residual_estimate < tolerance {
                break;
            }

            if k + 1 < restart_dim {
                basis.push(w.mapv(|v| v / h_next));
            }
        }

        // Solve the small upper-triangular least-squares system and fold the
        // correction into the current approximate solution.
        let y = solve_hessenberg_triangular(&hessenberg, &g, steps_used)?;
        for (j, y_j) in y.iter().enumerate() {
            for i in 0..n {
                x[i] += *y_j * basis[j][i];
            }
        }
    }

    // GMRES is a numerical method: restarted GMRES(m) with m < n is not
    // guaranteed to converge for every nonsingular matrix (unlike full,
    // unrestricted GMRES). Verify the true residual instead of silently
    // returning a solution that never actually met the requested tolerance.
    let ax = matrix_vector_multiply(matrix, &x.view())?;
    let mut final_residual_vec = Array1::<F>::zeros(n);
    for i in 0..n {
        final_residual_vec[i] = rhs[i] - ax[i];
    }
    let final_residual = vector_norm(&final_residual_vec.view());

    if final_residual < tolerance {
        Ok(x)
    } else {
        Err(InterpolateError::NumericalInstability {
            message: format!(
                "GMRES({restart_dim}) failed to converge within {max_restarts} restart cycle(s) \
                 ({total_iterations} total Krylov iterations): residual norm {final_residual} \
                 exceeds tolerance {tolerance}"
            ),
        })
    }
}

/// Compute a numerically stable Givens rotation `(c, s)` such that
/// `c * a + s * b = sqrt(a^2 + b^2)` and `-s * a + c * b = 0`.
fn givens_rotation<F>(a: F, b: F) -> (F, F)
where
    F: Float,
{
    if b == F::zero() {
        (F::one(), F::zero())
    } else if b.abs() > a.abs() {
        let tau = a / b;
        let s = F::one() / (F::one() + tau * tau).sqrt();
        let c = s * tau;
        (c, s)
    } else {
        let tau = b / a;
        let c = F::one() / (F::one() + tau * tau).sqrt();
        let s = c * tau;
        (c, s)
    }
}

/// Back-substitute the upper-triangular system formed by the first `k`
/// rows/columns of a (possibly larger) Hessenberg-derived matrix against the
/// first `k` entries of `g`, as produced by [`solve_iterative_gmres`].
fn solve_hessenberg_triangular<F>(
    hessenberg: &Array2<F>,
    g: &Array1<F>,
    k: usize,
) -> InterpolateResult<Array1<F>>
where
    F: Float + FromPrimitive + Debug + Display + AddAssign + SubAssign,
{
    let mut y = Array1::<F>::zeros(k);
    for i in (0..k).rev() {
        let mut sum = g[i];
        for j in (i + 1)..k {
            sum -= hessenberg[(i, j)] * y[j];
        }

        let diagonal = hessenberg[(i, i)];
        if diagonal.abs() < super::types::machine_epsilon::<F>() {
            return Err(InterpolateError::NumericalInstability {
                message: format!("GMRES: zero pivot in Hessenberg system at position {i}"),
            });
        }

        y[i] = sum / diagonal;
    }

    Ok(y)
}

/// Solve using regularization
///
/// Solves the Tikhonov-regularized system `(A + mu I) x = b` (not `A x = b`) with `mu` the
/// regularization recommended by the condition report (or `1000 eps` when none is given).
fn solve_regularized<F>(
    matrix: &ArrayView2<F>,
    rhs: &ArrayView1<F>,
    report: &EnhancedStabilityReport<F>,
) -> InterpolateResult<Array1<F>>
where
    F: Float + FromPrimitive + Debug + Display + AddAssign + SubAssign + Clone,
{
    let regularization_param = report
        .condition_report
        .recommended_regularization
        .unwrap_or_else(|| {
            super::types::machine_epsilon::<F>()
                * F::from(1000.0).unwrap_or_else(|| {
                    F::from(1000.0).expect("Failed to convert constant to float")
                })
        });

    let regularized_matrix =
        super::regularization::apply_tikhonov_regularization(matrix, regularization_param)?;

    // Solve regularized system
    solve_direct_lu(&regularized_matrix.view(), rhs, report, None)
}

/// Determine the solving strategy from the matrix properties
///
/// A direct factorization is always chosen: Cholesky for symmetric positive definite matrices,
/// pivoted LU otherwise.  (Iterative methods and regularization are never selected
/// automatically; use [`solve_with_explicit_strategy`].)
fn determine_solve_strategy<F>(
    condition_report: &ConditionReport<F>,
    _edge_case_report: &EdgeCaseReport<F>,
) -> SolveStrategy
where
    F: Float + FromPrimitive + Debug + Display + AddAssign + SubAssign,
{
    if condition_report.diagnostics.is_symmetric
        && condition_report.diagnostics.is_positive_definite == Some(true)
    {
        SolveStrategy::DirectCholesky
    } else {
        SolveStrategy::DirectLU
    }
}

/// Create convergence information based on matrix properties
///
/// `recommended_tolerance` is the relative residual `||b - A x|| / ||b||` that the iterative
/// solvers must reach (`100 eps`); `expected_iterations` is the textbook estimate from the
/// condition number (direct methods: 1).
fn create_convergence_info<F>(
    condition_report: &ConditionReport<F>,
    strategy: SolveStrategy,
) -> ConvergenceInfo<F>
where
    F: Float + FromPrimitive + Debug + Display + AddAssign + SubAssign,
{
    let condition_number = condition_report.condition_number;

    // Estimate iterations based on condition number and method
    let base_iterations = match strategy {
        SolveStrategy::IterativeCG => {
            // CG convergence depends on sqrt(condition number)
            let sqrt_cond = condition_number.sqrt();
            (sqrt_cond.ln()
                * F::from(10.0)
                    .unwrap_or_else(|| F::from(10.0).expect("Failed to convert constant to float")))
            .ceil()
            .to_usize()
            .unwrap_or(50)
        }
        SolveStrategy::IterativeGMRES => {
            // GMRES may need more iterations
            (condition_number.ln()
                * F::from(5.0)
                    .unwrap_or_else(|| F::from(5.0).expect("Failed to convert constant to float")))
            .ceil()
            .to_usize()
            .unwrap_or(100)
        }
        _ => 1, // Direct methods
    };

    let expected_iterations = base_iterations.clamp(1, 1000);

    let recommended_tolerance = condition_report.diagnostics.machine_epsilon
        * F::from(100.0)
            .unwrap_or_else(|| F::from(100.0).expect("Failed to convert constant to float"));

    // Recommend preconditioning for iterative methods with poor conditioning
    let needs_preconditioning = matches!(
        strategy,
        SolveStrategy::IterativeCG | SolveStrategy::IterativeGMRES
    ) && condition_number
        > F::from(1e10)
            .unwrap_or_else(|| F::from(1e10).expect("Failed to convert constant to float"));

    ConvergenceInfo {
        expected_iterations,
        recommended_tolerance,
        needs_preconditioning,
    }
}

/// Matrix-vector multiplication
fn matrix_vector_multiply<F>(
    matrix: &ArrayView2<F>,
    vector: &ArrayView1<F>,
) -> InterpolateResult<Array1<F>>
where
    F: Float + AddAssign,
{
    let (m, n) = matrix.dim();
    if n != vector.len() {
        return Err(InterpolateError::ShapeMismatch {
            expected: format!("{} elements", n),
            actual: format!("{} elements", vector.len()),
            object: "matrix-vector multiplication".to_string(),
        });
    }

    let mut result = Array1::zeros(m);
    for i in 0..m {
        for j in 0..n {
            result[i] += matrix[(i, j)] * vector[j];
        }
    }

    Ok(result)
}

/// Compute dot product of two vectors
fn dot_product<F>(a: &ArrayView1<F>, b: &ArrayView1<F>) -> F
where
    F: Float + AddAssign,
{
    let mut result = F::zero();
    for (x, y) in a.iter().zip(b.iter()) {
        result += *x * *y;
    }
    result
}

/// Compute vector norm
fn vector_norm<F>(vector: &ArrayView1<F>) -> F
where
    F: Float + AddAssign,
{
    dot_product(vector, vector).sqrt()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::numerical_stability_modules::{
        EdgeCaseReport, StabilityDiagnostics, StabilityLevel,
    };
    use scirs2_core::ndarray::Array2;

    #[test]
    fn test_solve_well_conditioned_system() {
        let matrix =
            Array2::from_shape_vec((2, 2), vec![2.0, 1.0, 1.0, 3.0]).expect("Operation failed");
        let rhs = Array1::from_vec(vec![1.0, 2.0]);

        let (solution, report) =
            solve_with_enhanced_monitoring(&matrix.view(), &rhs.view()).expect("Operation failed");

        // Verify solution: Ax should equal b
        let verification =
            matrix_vector_multiply(&matrix.view(), &solution.view()).expect("Operation failed");
        for i in 0..rhs.len() {
            assert!((verification[i] - rhs[i]).abs() < 1e-10);
        }

        assert!(report.condition_report.is_well_conditioned);
        assert_eq!(report.recommended_strategy, SolveStrategy::DirectCholesky);
    }

    #[test]
    fn test_lu_decomposition() {
        let matrix =
            Array2::from_shape_vec((3, 3), vec![2.0, 1.0, 1.0, 1.0, 3.0, 2.0, 1.0, 0.0, 0.0])
                .expect("Operation failed");

        let lu = LuFactorization::factor(&matrix.view()).expect("Operation failed");

        // Verify dimensions
        assert_eq!(lu.factors().nrows(), 3);
        assert_eq!(lu.factors().ncols(), 3);
        assert_eq!(lu.permutation().len(), 3);
    }

    #[test]
    fn test_qr_decomposition() {
        let matrix =
            Array2::from_shape_vec((3, 3), vec![1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0])
                .expect("Operation failed");

        let qr = HouseholderQr::factor(&matrix.view()).expect("Operation failed");
        let r = qr.r_factor();

        // |R| of the identity is the identity (signs of Householder R are arbitrary)
        for i in 0..3 {
            for j in 0..3 {
                if i == j {
                    assert!((r[(i, j)].abs() - 1.0).abs() < 1e-14);
                } else {
                    assert!(r[(i, j)].abs() < 1e-14);
                }
            }
        }
    }

    fn hilbert(n: usize) -> Array2<f64> {
        Array2::from_shape_fn((n, n), |(i, j)| 1.0 / ((i + j + 1) as f64))
    }

    #[test]
    fn monitored_solve_is_accurate_for_ill_conditioned_spd() {
        // H_8 (cond 1.5e10): the monitored solve must be accurate to cond * eps, not return a
        // loose iterate.
        let a = hilbert(8);
        let x_true = Array1::from_vec((1..=8).map(|k| k as f64).collect());
        let b = a.dot(&x_true);
        let (x, report) = solve_with_enhanced_monitoring(&a.view(), &b.view()).expect("solve");
        assert_eq!(report.recommended_strategy, SolveStrategy::DirectCholesky);
        let cond = report.condition_report.condition_number;
        let bound = 8.0 * cond * f64::EPSILON * 8.0;
        for i in 0..8 {
            assert!(
                (x[i] - x_true[i]).abs() <= bound,
                "component {i}: {} vs {}, bound {bound:e}",
                x[i],
                x_true[i]
            );
        }
        // residual of the refined solution is at rounding level
        let r = &b - &a.dot(&x);
        assert!(r.iter().all(|v| v.abs() < 1e-14));
    }

    #[test]
    fn monitored_solve_rejects_numerically_singular_matrices() {
        // H_14 has condition number ~ 1e18 > 1/eps
        let a = hilbert(14);
        let b = Array1::from_elem(14, 1.0);
        let err = solve_with_stability_monitoring(&a.view(), &b.view()).expect_err("singular");
        assert!(format!("{err}").contains("numerically singular"));
        // exactly singular
        let s = Array2::from_shape_vec((2, 2), vec![1.0, 2.0, 2.0, 4.0]).expect("shape");
        assert!(
            solve_with_stability_monitoring(&s.view(), &Array1::from_elem(2, 1.0).view()).is_err()
        );
    }

    #[test]
    fn monitored_solve_handles_indefinite_symmetric_systems_by_lu() {
        // zero diagonal, symmetric indefinite: the RBF systems of conditionally positive kernels
        let a = Array2::from_shape_vec((3, 3), vec![0.0, 2.0, 1.0, 2.0, 0.0, 3.0, 1.0, 3.0, 0.0])
            .expect("shape");
        let x_true = Array1::from_vec(vec![1.0, -2.0, 3.0]);
        let b = a.dot(&x_true);
        let (x, report) = solve_with_enhanced_monitoring(&a.view(), &b.view()).expect("solve");
        assert_eq!(report.recommended_strategy, SolveStrategy::DirectLU);
        assert_eq!(
            report.condition_report.diagnostics.is_positive_definite,
            Some(false)
        );
        for i in 0..3 {
            assert!((x[i] - x_true[i]).abs() < 1e-13);
        }
    }

    #[test]
    fn explicit_strategies_agree_on_a_well_conditioned_system() {
        let a = Array2::from_shape_vec((3, 3), vec![4.0, 1.0, 0.0, 1.0, 4.0, 1.0, 0.0, 1.0, 4.0])
            .expect("shape");
        let x_true = Array1::from_vec(vec![1.0, -2.0, 0.5]);
        let b = a.dot(&x_true);
        for strategy in [
            SolveStrategy::DirectLU,
            SolveStrategy::DirectCholesky,
            SolveStrategy::DirectQR,
            SolveStrategy::IterativeCG,
            SolveStrategy::IterativeGMRES,
        ] {
            let (x, _) = solve_with_explicit_strategy(&a.view(), &b.view(), strategy)
                .unwrap_or_else(|e| panic!("{strategy:?} failed: {e}"));
            for i in 0..3 {
                assert!(
                    (x[i] - x_true[i]).abs() < 1e-12,
                    "{strategy:?} component {i}"
                );
            }
        }
    }

    #[test]
    fn conjugate_gradients_report_non_convergence() {
        // [[1,2],[2,1]] is symmetric indefinite: p'Ap = -2 < 0 at the first step with
        // b = [1,-1] (p = b), so CG must fail loudly instead of returning an iterate
        let a = Array2::from_shape_vec((2, 2), vec![1.0, 2.0, 2.0, 1.0]).expect("shape");
        let b = Array1::from_vec(vec![1.0, -1.0]);
        let err = solve_with_explicit_strategy(&a.view(), &b.view(), SolveStrategy::IterativeCG)
            .expect_err("CG on an indefinite matrix must fail");
        assert!(format!("{err}").contains("conjugate gradients"), "{err}");

        // iteration budget exhausted: CG cannot reach rounding level on H_12 (cond ~ 1e17)
        // within its budget
        let h = hilbert(12);
        let rhs = Array1::from_elem(12, 1.0);
        let err = solve_with_explicit_strategy(&h.view(), &rhs.view(), SolveStrategy::IterativeCG)
            .expect_err("CG must report non-convergence on H_12");
        assert!(format!("{err}").contains("did not converge"), "{err}");
    }

    #[test]
    fn test_iterative_cg() {
        // Test CG on a simple SPD system
        let matrix =
            Array2::from_shape_vec((2, 2), vec![2.0, 0.0, 0.0, 2.0]).expect("Operation failed");
        let rhs = Array1::from_vec(vec![4.0, 6.0]);

        let mut report = EnhancedStabilityReport {
            condition_report: ConditionReport {
                condition_number: 1.0,
                is_well_conditioned: true,
                recommended_regularization: None,
                stability_level: StabilityLevel::Excellent,
                diagnostics: StabilityDiagnostics::default(),
            },
            edge_case_report: EdgeCaseReport::default(),
            recommended_strategy: SolveStrategy::IterativeCG,
            convergence_info: ConvergenceInfo {
                expected_iterations: 10,
                recommended_tolerance: 1e-10,
                needs_preconditioning: false,
            },
            needs_iterative_refinement: false,
        };

        let solution =
            solve_iterative_cg(&matrix.view(), &rhs.view(), &report).expect("Operation failed");

        // Expected solution: [2.0, 3.0]
        assert!((solution[0] - 2.0).abs() < 1e-6);
        assert!((solution[1] - 3.0).abs() < 1e-6);
    }

    /// Build the 6x6 nonsymmetric, strongly diagonally-dominant (hence
    /// well-conditioned) tridiagonal test matrix shared by the GMRES tests
    /// below: diagonal 30, superdiagonal 3, subdiagonal -2.
    ///
    /// This matrix is deliberately adversarial for a *fixed step-size*
    /// Richardson iteration with alpha = 0.1 (which is what the previous
    /// "GMRES placeholder" actually computed): its eigenvalues cluster
    /// around 30, so `1 - alpha * eig ~ 1 - 3 = -2`, giving a spectral
    /// radius of about 2 for the Richardson iteration matrix and causing it
    /// to diverge to the order of 1e17-1e18 within 50 iterations instead of
    /// converging. Real GMRES, in contrast, must converge to machine
    /// precision within at most n = 6 Krylov steps (in exact arithmetic).
    fn gmres_test_matrix() -> Array2<f64> {
        let n = 6;
        let mut data = vec![0.0; n * n];
        for i in 0..n {
            data[i * n + i] = 30.0;
            if i + 1 < n {
                data[i * n + (i + 1)] = 3.0;
            }
            if i > 0 {
                data[i * n + (i - 1)] = -2.0;
            }
        }
        Array2::from_shape_vec((n, n), data).expect("Operation failed")
    }

    fn gmres_test_report(expected_iterations: usize) -> EnhancedStabilityReport<f64> {
        EnhancedStabilityReport {
            condition_report: ConditionReport {
                condition_number: 10.0,
                is_well_conditioned: true,
                recommended_regularization: None,
                stability_level: StabilityLevel::Poor,
                diagnostics: StabilityDiagnostics::default(),
            },
            edge_case_report: EdgeCaseReport::default(),
            recommended_strategy: SolveStrategy::IterativeGMRES,
            convergence_info: ConvergenceInfo {
                expected_iterations,
                recommended_tolerance: 1e-10,
                needs_preconditioning: false,
            },
            needs_iterative_refinement: false,
        }
    }

    #[test]
    fn test_gmres_nonsymmetric_well_conditioned_converges() {
        // Non-constant right-hand side / solution (not all-ones), so the
        // test can actually distinguish a real solve from a fabricated one.
        let matrix = gmres_test_matrix();
        let x_true = Array1::from_vec(vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0]);
        let rhs = matrix_vector_multiply(&matrix.view(), &x_true.view()).expect("Operation failed");

        // expected_iterations = 50 clamps the restart dimension to n = 6,
        // i.e. a single, unrestarted GMRES cycle.
        let report = gmres_test_report(50);

        let solution = solve_iterative_gmres(&matrix.view(), &rhs.view(), &report)
            .expect("real GMRES must converge on a well-conditioned nonsymmetric system");

        // The old placeholder (fixed alpha = 0.1 Richardson iteration)
        // diverges on this matrix to residuals on the order of 1e17-1e18
        // within its 50-iteration cap; real GMRES must land far below the
        // requested tolerance instead.
        let verification =
            matrix_vector_multiply(&matrix.view(), &solution.view()).expect("Operation failed");
        for i in 0..rhs.len() {
            assert!(
                (verification[i] - rhs[i]).abs() < 1e-8,
                "residual too large at index {i}: {} vs {}",
                verification[i],
                rhs[i]
            );
        }
        for i in 0..x_true.len() {
            assert!(
                (solution[i] - x_true[i]).abs() < 1e-6,
                "component {i}: got {}, expected {}",
                solution[i],
                x_true[i]
            );
        }
    }

    #[test]
    fn test_gmres_restart_cycle_reaches_convergence() {
        // Same well-conditioned nonsymmetric system, but expected_iterations
        // = 5 clamps the Krylov restart dimension to 5 < n = 6, forcing at
        // least one actual restart cycle (not just a single Arnoldi pass)
        // to reach the requested tolerance. This exercises the restart
        // logic itself, which the old placeholder never had at all.
        let matrix = gmres_test_matrix();
        let x_true = Array1::from_vec(vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0]);
        let rhs = matrix_vector_multiply(&matrix.view(), &x_true.view()).expect("Operation failed");

        let report = gmres_test_report(5);

        let solution = solve_iterative_gmres(&matrix.view(), &rhs.view(), &report)
            .expect("restarted GMRES(5) must still converge on this well-conditioned system");

        let verification =
            matrix_vector_multiply(&matrix.view(), &solution.view()).expect("Operation failed");
        for i in 0..rhs.len() {
            assert!(
                (verification[i] - rhs[i]).abs() < 1e-8,
                "residual too large at index {i}: {} vs {}",
                verification[i],
                rhs[i]
            );
        }
    }

    #[test]
    fn test_gmres_via_stability_monitoring_dispatch() {
        // Exercise the same `solve_with_strategy` dispatch that
        // `solve_with_enhanced_monitoring` / `solve_with_stability_monitoring`
        // (the crate-root-exported entry point) use internally, with
        // `recommended_strategy` explicitly set to `IterativeGMRES`. This
        // confirms the dispatch match arm actually reaches the real GMRES
        // implementation and returns an accurate solution end to end.
        let matrix = gmres_test_matrix();
        let x_true = Array1::from_vec(vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0]);
        let rhs = matrix_vector_multiply(&matrix.view(), &x_true.view()).expect("Operation failed");

        let report = gmres_test_report(50);
        let solution = solve_with_strategy(&matrix.view(), &rhs.view(), &report, None)
            .expect("dispatch to IterativeGMRES must succeed and converge");

        let verification =
            matrix_vector_multiply(&matrix.view(), &solution.view()).expect("Operation failed");
        for i in 0..rhs.len() {
            assert!((verification[i] - rhs[i]).abs() < 1e-8);
        }
    }

    #[test]
    fn test_givens_rotation_zeroes_second_component() {
        let (c, s) = givens_rotation(3.0_f64, 4.0);
        // Applying [c s; -s c] to [a, b] must zero the second component and
        // produce the Euclidean norm in the first, with (c, s) on the unit
        // circle.
        let r = c * 3.0 + s * 4.0;
        let zeroed = -s * 3.0 + c * 4.0;
        assert!((r - 5.0).abs() < 1e-12);
        assert!(zeroed.abs() < 1e-12);
        assert!((c * c + s * s - 1.0).abs() < 1e-12);

        // Degenerate case: b already zero.
        let (c0, s0) = givens_rotation(7.0_f64, 0.0);
        assert!((c0 - 1.0).abs() < 1e-12);
        assert!(s0.abs() < 1e-12);
    }
}
