use crate::error::SparseResult;
use crate::linalg::interface::LinearOperator;
use crate::linalg::iterative::{check_square_system, norm2, CombinedPreconditioner};
use crate::linalg::krylov_core::{self, initial_guess};
use scirs2_core::numeric::{Float, NumAssign, SparseElement};
use std::fmt::Display;
use std::iter::Sum;

/// Result of QMR solver
#[derive(Debug, Clone)]
pub struct QMRResult<F> {
    pub x: Vec<F>,
    pub iterations: usize,
    pub residual_norm: F,
    pub converged: bool,
    pub message: String,
}

/// Options for QMR solver
pub struct QMROptions<F> {
    pub max_iter: usize,
    pub rtol: F,
    pub atol: F,
    pub x0: Option<Vec<F>>,
    pub left_preconditioner: Option<Box<dyn LinearOperator<F>>>,
    pub right_preconditioner: Option<Box<dyn LinearOperator<F>>>,
}

impl<F: Float> Default for QMROptions<F> {
    fn default() -> Self {
        Self {
            max_iter: 1000,
            rtol: F::from(1e-8).expect("Failed to convert constant to float"),
            atol: F::from(1e-12).expect("Failed to convert constant to float"),
            x0: None,
            left_preconditioner: None,
            right_preconditioner: None,
        }
    }
}

/// QMR (Quasi-Minimal Residual) solver for non-symmetric systems
///
/// The variant with coupled two-term recurrences (Freund & Nachtigal, 1994),
/// without look-ahead: a breakdown of the Lanczos process is reported. It needs
/// products with the transposed matrix.
#[allow(dead_code)]
pub fn qmr<F>(
    a: &dyn LinearOperator<F>,
    b: &[F],
    options: QMROptions<F>,
) -> SparseResult<QMRResult<F>>
where
    F: Float + SparseElement + NumAssign + Sum + Display + 'static,
{
    check_square_system(a, b, "QMR")?;
    let x0 = initial_guess(options.x0.as_ref(), b.len())?;
    let tolerance = F::max(options.atol, options.rtol * norm2(b));
    let m =
        CombinedPreconditioner::new(&options.left_preconditioner, &options.right_preconditioner);
    let forward = |x: &[F]| m.matvec(x);
    let adjoint = |x: &[F]| m.rmatvec(x);
    let outcome = krylov_core::qmr(
        &|x| a.matvec(x),
        &|x| a.rmatvec(x),
        m.is_some().then_some(&forward as krylov_core::Apply<F>),
        m.is_some().then_some(&adjoint as krylov_core::Apply<F>),
        b,
        x0,
        tolerance,
        options.max_iter,
    )?;
    let message = if outcome.converged {
        format!("Converged in {} iterations", outcome.iterations)
    } else if outcome.iterations >= options.max_iter {
        format!(
            "Did not converge in {} iterations. Residual: {}",
            options.max_iter, outcome.residual_norm
        )
    } else {
        format!("Did not converge: {}", outcome.message)
    };
    Ok(QMRResult {
        x: outcome.x,
        iterations: outcome.iterations,
        residual_norm: outcome.residual_norm,
        converged: outcome.converged,
        message,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::linalg::interface::{DiagonalOperator, IdentityOperator};

    #[test]
    fn test_qmr_identity() {
        // Test QMR with identity matrix: x = b
        let identity = IdentityOperator::<f64>::new(3);
        let b = vec![1.0, 2.0, 3.0];
        let options = QMROptions::default();

        let result = qmr(&identity, &b, options).expect("Operation failed");
        assert!(result.converged);
        assert_eq!(result.iterations, 1); // Should converge in 1 iteration
        for (i, &b_val) in b.iter().enumerate() {
            assert!((result.x[i] - b_val).abs() < 1e-10);
        }
    }

    #[test]
    fn test_qmr_diagonal() {
        // Test QMR with diagonal matrix
        let diag = vec![2.0, 3.0, 4.0];
        let diagonal = DiagonalOperator::new(diag.clone());
        let b = vec![2.0, 6.0, 8.0]; // [2, 3, 4] * [1, 2, 2] = [2, 6, 8]
        let expected = [1.0, 2.0, 2.0];

        let options = QMROptions {
            rtol: 1e-10,
            atol: 1e-12,
            ..Default::default()
        };

        let result = qmr(&diagonal, &b, options).expect("Operation failed");
        assert!(result.converged);
        assert!(result.iterations <= 10); // May take a few more iterations
        for (i, &exp_val) in expected.iter().enumerate() {
            assert!(
                (result.x[i] - exp_val).abs() < 1e-9,
                "x[{}] = {} != {}",
                i,
                result.x[i],
                exp_val
            );
        }
    }

    #[test]
    fn test_qmr_with_initial_guess() {
        // Test QMR with a good initial guess
        let identity = IdentityOperator::<f64>::new(3);
        let b = vec![1.0, 2.0, 3.0];
        let x0 = vec![0.9, 1.9, 2.9]; // Close to solution

        let options = QMROptions {
            x0: Some(x0),
            rtol: 1e-10,
            atol: 1e-12,
            ..Default::default()
        };

        let result = qmr(&identity, &b, options).expect("Operation failed");
        assert!(result.converged);
        assert!(result.iterations <= 1); // Should converge very quickly
        for (i, &b_val) in b.iter().enumerate() {
            assert!((result.x[i] - b_val).abs() < 1e-10);
        }
    }

    #[test]
    fn test_qmr_max_iterations() {
        // Test QMR with a hard problem and limited iterations
        let diag = vec![1e-8, 1.0, 1.0]; // Ill-conditioned diagonal matrix
        let diagonal = DiagonalOperator::new(diag.clone());
        let b = vec![1.0, 1.0, 1.0];

        let options = QMROptions {
            max_iter: 5,
            rtol: 1e-10,
            atol: 1e-12,
            ..Default::default()
        };

        let result = qmr(&diagonal, &b, options).expect("Operation failed");
        if !result.converged {
            assert_eq!(result.iterations, 5);
            assert!(result.message.contains("Did not converge"));
        }
    }
}
